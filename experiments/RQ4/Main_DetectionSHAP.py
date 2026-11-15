import os
from pathlib import Path
import datetime
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, precision_score, recall_score
from catboost import CatBoostClassifier

from Complete_feature import APP_FEATURES
from Dynamtic_Feature_Extraction import FeatureExtractor
from GPTseq import train_sequence_model, compute_anomaly_feature_for_dataset
def select_topk_plus_gpt(shap_values, feature_names, X, gpt_name, K=6):
    """
    从 SHAP 结果中筛选 Top-K 最重要特征 + GPT 特征
    """
    shap_values = np.array(shap_values)
    feature_names = np.array(feature_names)

    # 计算 mean SHAP 重要度
    mean_importance = np.mean(np.abs(shap_values), axis=0)

    # 前 K 个索引
    topk_idx = np.argsort(mean_importance)[::-1][:K]

    # GPT 特征的位置
    if gpt_name not in feature_names:
        raise ValueError(f"未找到 GPT 特征: {gpt_name}")
    gpt_idx = np.where(feature_names == gpt_name)[0][0]

    # 合并 index
    final_idx = sorted(set(topk_idx.tolist() + [gpt_idx]))

    return (
        shap_values[:, final_idx],   # SHAP
        feature_names[final_idx],    # 名字
        X[:, final_idx]              # 原值
    )


# ======================= 一些小工具函数 =======================

def classification_report_binary(y_true, y_pred, y_score=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    if y_score is None:
        y_score = y_pred
    auc = roc_auc_score(y_true, y_score)

    return (
        f"P={precision:.4f} R={recall:.4f} "
        f"ACC={acc:.4f} F1={f1:.4f} MCC={mcc:.4f} AUC={auc:.4f}"
    )


# ======================= GatedCatBoostNet =======================

class GatedCatBoostNet:
    """
    CatBoost + MLP + GatingNet
    - CatBoost: 稳定树模型
    - MLP: 捕获非线性关系（特别是 GPT 特征）
    - GatingNet: 动态融合两者
    此类负责：
      1. 训练 CatBoost, MLP, Gate
      2. 提供 blended 预测接口，用于 Kernel SHAP
    """

    def __init__(self, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.cb_model = None
        self.mlp = None
        self.gate = None
        self.label_encoder = None
        self.feature_names = None

    def fit(self, X_train_df, y_train_raw, X_test_df, y_test_raw):
        """
        X_train_df, X_test_df: pandas.DataFrame
        y_*_raw: 原始标签（0/1 或字符串）
        """

        # ------- 一些基础准备 -------
        self.feature_names = list(X_train_df.columns)

        # 不对 CatBoost 做标准化，直接使用原始数值
        X_train = X_train_df.values.astype(np.float32)
        X_test = X_test_df.values.astype(np.float32)

        # 标签编码
        le = LabelEncoder()
        y_train = le.fit_transform(y_train_raw)
        y_test = le.transform(y_test_raw)
        self.label_encoder = le

        num_classes = len(np.unique(y_train))
        input_dim = X_train.shape[1]
        hidden_dim = min(128, max(32, input_dim * 2))

        # ================= 1️⃣ 训练 CatBoost =================
        print("[INFO] 训练 CatBoost...")
        cb_model = CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3,
            loss_function='Logloss',
            verbose=0,
            random_state=42
        )
        cb_model.fit(X_train, y_train)
        self.cb_model = cb_model

        cb_train_proba = cb_model.predict_proba(X_train)
        cb_test_proba = cb_model.predict_proba(X_test)

        # ================= 2️⃣ 训练 MLP =================
        print("[INFO] 训练 MLP...")

        class SmallMLP(nn.Module):
            def __init__(self, in_dim, hidden, out_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(hidden, hidden // 2),
                    nn.ReLU(),
                    nn.Linear(hidden // 2, out_dim)
                )

            def forward(self, x):
                return self.net(x)

        mlp = SmallMLP(input_dim, hidden_dim, num_classes).to(self.device)
        optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        X_test_t = torch.tensor(X_test, dtype=torch.float32, device=self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.long, device=self.device)

        for epoch in range(80):
            mlp.train()
            optimizer.zero_grad()
            logits = mlp(X_train_t)
            loss = criterion(logits, y_train_t)
            loss.backward()
            optimizer.step()
            if epoch % 10 == 0:
                print(f"[MLP] Epoch {epoch} | loss={loss.item():.4f}")

        mlp.eval()
        with torch.no_grad():
            mlp_train_proba = F.softmax(mlp(X_train_t), dim=1).cpu().numpy()
            mlp_test_proba = F.softmax(mlp(X_test_t), dim=1).cpu().numpy()

        self.mlp = mlp

        # ================= 3️⃣ 训练 Gate 网络 =================
        print("[INFO] 训练 GatingNet...")

        class GatingNet(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.fc = nn.Sequential(
                    nn.Linear(input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                    nn.Softmax(dim=1)
                )

            def forward(self, x):
                return self.fc(x)

        gate = GatingNet(input_dim).to(self.device)
        optimizer_g = torch.optim.Adam(gate.parameters(), lr=1e-3)

        gate.train()
        for epoch in range(60):
            optimizer_g.zero_grad()
            weights = gate(X_train_t)  # [batch, 2]
            w_cb = weights[:, 0].unsqueeze(1)
            w_mlp = weights[:, 1].unsqueeze(1)

            blended = (
                w_cb * torch.tensor(cb_train_proba, dtype=torch.float32, device=self.device) +
                w_mlp * torch.tensor(mlp_train_proba, dtype=torch.float32, device=self.device)
            )
            loss = criterion(blended, y_train_t)
            loss.backward()
            optimizer_g.step()

            if epoch % 10 == 0:
                print(f"[Gate] Epoch {epoch} | loss={loss.item():.4f}")

        gate.eval()
        self.gate = gate

        # ================= 4️⃣ 推理（融合结果） =================
        print("[INFO] 测试集融合推理...")

        with torch.no_grad():
            weights_test = gate(X_test_t)
            w_cb_test = weights_test[:, 0].unsqueeze(1)
            w_mlp_test = weights_test[:, 1].unsqueeze(1)

            blended_test = (
                w_cb_test.cpu().numpy() * cb_test_proba +
                w_mlp_test.cpu().numpy() * mlp_test_proba
            )
            preds = np.argmax(blended_test, axis=1)

        acc = accuracy_score(y_test, preds)
        print(f"\n🔥 GatedCatBoostNet 测试集准确率: {acc:.4f}")
        print(classification_report_binary(y_test, preds, blended_test[:, 1]))

        # 保存一些中间量给解释用
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.cb_train_proba = cb_train_proba
        self.cb_test_proba = cb_test_proba
        self.mlp_train_proba = mlp_train_proba
        self.mlp_test_proba = mlp_test_proba

    # 用于 Kernel SHAP 的最终预测函数（输出正类概率）
    def blended_predict_proba(self, X_np):
        X_np = np.array(X_np, dtype=np.float32)
        X_t = torch.tensor(X_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            cb_p = self.cb_model.predict_proba(X_np)  # [N, C]
            mlp_p = F.softmax(self.mlp(X_t), dim=1).cpu().numpy()
            w = self.gate(X_t).cpu().numpy()[:, 1:2]  # 取 MLP 权重
            blended = w * mlp_p + (1 - w) * cb_p
        # 返回正类概率
        return blended[:, 1]


# ======================= 主脚本 =======================

if __name__ == "__main__":
    # ---------- 参数 ----------
    proj = os.getenv("BACALARM_PROJECT", "memos")
    simulation = os.getenv("BACALARM_SIMULATION", "BACAlarm")
    GPT_FEATURE_NAME = "GPT_Sequence_Anomaly"

    base_dir = Path(__file__).resolve().parent
    train_path = base_dir / "Sim_Train" / proj / f"{simulation}.csv"
    test_path = base_dir / "Test_Traffic" / proj / f"{proj}.csv"

    out_prefix = f"{proj}_GatedCatBoostNet"
    result_dir = base_dir / "result_fig"
    result_dir.mkdir(exist_ok=True)

    # ==========================================================
    # Step 1. 训练 GPT 序列异常模型
    # ==========================================================
    print("[INFO] 训练 GPT 序列异常模型...")
    train_sequence_model(str(base_dir), proj=proj, simulation=simulation, epochs=10)

    # ==========================================================
    # Step 2. 提取统计特征
    # ==========================================================
    print("[INFO] 提取统计特征...")
    train_extractor = FeatureExtractor(train_path, features=APP_FEATURES)
    test_extractor = FeatureExtractor(test_path, features=APP_FEATURES)

    train_features_df, train_labels = train_extractor.get_features()
    test_features_df, test_labels = test_extractor.get_features()

    # ==========================================================
    # Step 3. 计算 GPT 序列异常特征并拼接
    # ==========================================================
    print("[INFO] 计算 GPT 序列异常特征...")
    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    train_seq = compute_anomaly_feature_for_dataset(train_raw, base_dir=str(base_dir), project=proj)
    test_seq = compute_anomaly_feature_for_dataset(test_raw, base_dir=str(base_dir), project=proj)

    train_features_df[GPT_FEATURE_NAME] = train_seq["seq_anomaly_score"].values
    test_features_df[GPT_FEATURE_NAME] = test_seq["seq_anomaly_score"].values

    # 对齐列
    cols = test_features_df.columns
    train_features_df = train_features_df.reindex(columns=cols, fill_value=0)
    test_features_df = test_features_df.reindex(columns=cols, fill_value=0)

    # ==========================================================
    # Step 4. 训练 GatedCatBoostNet
    # ==========================================================
    model = GatedCatBoostNet()
    model.fit(train_features_df, train_labels, test_features_df, test_labels)

    # ==========================================================
    # Step 5. CatBoost SHAP（Tree SHAP）
    # ==========================================================
    print("[INFO] CatBoost SHAP 分析...")
    X_test = model.X_test
    feature_names = np.array(model.feature_names)

    explainer_cb = shap.TreeExplainer(model.cb_model)
    shap_values_cb = explainer_cb.shap_values(X_test, check_additivity=False)

    # 二分类时 shap_values_cb 是 list: [class0, class1]
    if isinstance(shap_values_cb, list):
        shap_values_cb_arr = shap_values_cb[1]
    else:
        shap_values_cb_arr = shap_values_cb
        
        # ---- Top6 + GPT ----
    

    # 去掉全 0 特征
    non_zero_mask_cb = np.any(np.abs(shap_values_cb_arr) > 1e-8, axis=0)
    shap_cb_filtered = shap_values_cb_arr[:, non_zero_mask_cb]
    X_cb_filtered = X_test[:, non_zero_mask_cb]
    feat_cb_filtered = feature_names[non_zero_mask_cb]

    colors = ["#234669", "#3e739e", "#e6e3e6", "#d9a774"]
    cb_cmap = mcolors.LinearSegmentedColormap.from_list("custom_shap", colors, N=256)
    shap_cb_sel, feat_cb_sel, X_cb_sel = select_topk_plus_gpt(
        shap_cb_filtered, feat_cb_filtered, X_cb_filtered,
        gpt_name=GPT_FEATURE_NAME,
        K=6
    )

    # Summary 点图
    plt.figure(figsize=(24, 7))
    shap.summary_plot(
        shap_cb_sel,
        X_cb_sel,
        feature_names=feat_cb_sel,
        cmap=cb_cmap,
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_CatBoost_SHAP_summary.png", dpi=300)
    plt.close()

    # Bar 图
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_cb_filtered,
        X_cb_filtered,
        feature_names=feat_cb_filtered,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_CatBoost_SHAP_bar.png", dpi=300)
    plt.close()

    # ==========================================================
    # Step 6. MLP Deep SHAP（解释 MLP 内部）
    # ==========================================================
    print("[INFO] MLP Deep SHAP 分析... 可能稍慢")

    # 取一部分样本作为 background / eval，避免太慢
    X_train_t = torch.tensor(model.X_train, dtype=torch.float32, device=model.device)
    X_bg = X_train_t[:200]  # background
    X_eval = X_train_t[:500]

    explainer_mlp = shap.DeepExplainer(model.mlp, X_bg)
    shap_values_mlp = explainer_mlp.shap_values(X_eval)

    # 二分类：取正类
    if isinstance(shap_values_mlp, list):
        shap_mlp_arr = shap_values_mlp[1]
    else:
        shap_mlp_arr = shap_values_mlp

    X_eval_np = X_eval.detach().cpu().numpy()

    # Summary 图
    plt.figure(figsize=(24, 7))
    shap.summary_plot(
        shap_mlp_arr,
        X_eval_np,
        feature_names=model.feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_MLP_DeepSHAP_summary.png", dpi=300)
    plt.close()

    # Bar 图
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_mlp_arr,
        X_eval_np,
        feature_names=model.feature_names,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_MLP_DeepSHAP_bar.png", dpi=300)
    plt.close()

    # ==========================================================
    # Step 7. 最终融合模型的 Kernel SHAP
    # ==========================================================
    print("[INFO] Kernel SHAP 分析最终 Gated 模型（可能稍慢）...")

    # 选取一小部分样本，否则 KernelSHAP 会很慢
    X_bg_kernel = model.X_train[:200]
    X_eval_kernel = model.X_test[:200]

    explainer_kernel = shap.KernelExplainer(
        model.blended_predict_proba,
        X_bg_kernel
    )
    shap_values_kernel = explainer_kernel.shap_values(X_eval_kernel)

    shap_kernel_arr = np.array(shap_values_kernel)  # [samples, features]

    # Summary
    plt.figure(figsize=(24, 7))
    shap.summary_plot(
        shap_kernel_arr,
        X_eval_kernel,
        feature_names=model.feature_names,
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_KernelSHAP_summary.png", dpi=300)
    plt.close()

    # Bar
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_kernel_arr,
        X_eval_kernel,
        feature_names=model.feature_names,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_KernelSHAP_bar.png", dpi=300)
    plt.close()

    # ==========================================================
    # Step 8. Gate 权重 vs GPT 特征（关键证明图）
    # ==========================================================
    print("[INFO] 绘制 Gate 权重 vs GPT 特征关系...")

    gpt_idx = model.feature_names.index(GPT_FEATURE_NAME)
    gpt_values = model.X_train[:, gpt_idx]

    with torch.no_grad():
        gate_weights = model.gate(torch.tensor(model.X_train, dtype=torch.float32, device=model.device))
        mlp_weights = gate_weights[:, 1].cpu().numpy()  # 对 MLP 的权重

    plt.figure(figsize=(8, 6))
    plt.scatter(gpt_values, mlp_weights, alpha=0.3, s=10)
    plt.xlabel(GPT_FEATURE_NAME)
    plt.ylabel("Gate weight for MLP")
    plt.title("Influence of GPT feature on MLP weight")
    plt.tight_layout()
    plt.savefig(result_dir / f"{out_prefix}_GPT_vs_MLPWeight.png", dpi=300)
    plt.close()

    print(f"[INFO] All SHAP and gate figures were written to {result_dir}")
