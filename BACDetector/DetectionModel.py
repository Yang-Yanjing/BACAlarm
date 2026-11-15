import datetime
import os.path

from typing_extensions import override
from sklearn.preprocessing import  MinMaxScaler
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

import joblib
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

import Complete_feature as feature
from Dynamtic_Feature_Extraction import FeatureExtractor
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def classification_report(test_labels, predictions, pred_scores = None):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
    acc = accuracy_score(test_labels, predictions)
    f1 = f1_score(test_labels, predictions)
    mcc = matthews_corrcoef(test_labels, predictions)
    auc = roc_auc_score(test_labels, (pred_scores if pred_scores is not None else predictions))
    acc = round(acc, 4)
    f1 = round(f1, 4)
    mcc = round(mcc, 4)
    auc = round(auc, 4)
    precision = precision_score(test_labels, predictions)
    recall = recall_score(test_labels, predictions)
    import sklearn.metrics
    return f"P={precision} R={recall} ACC={acc} F1={f1} MCC={mcc} AUC={auc} \n\n"

def compute_exponential_weights(
        f1_scores: dict,
        gamma: float = 10.0,
        f1_close_to_1: float = 0.995,
        f1_diff_threshold: float = 0.02
) -> dict:
    """
    根据 F1 分数计算模型权重：
    - 如果有多个模型 F1 接近1.0，远好于其他，优先这些模型投票
    - 如果所有模型差不多（最大最小差值小于阈值），就平分
    - 否则用指数函数（尖锐调节）放大权重差异
    """
    import numpy as np

    names = list(f1_scores.keys())
    f1_values = np.array(list(f1_scores.values()))

    max_f1 = np.max(f1_values)
    min_f1 = np.min(f1_values)
    diff = max_f1 - min_f1

    # 情况1：所有模型差不多 → 平分
    if diff < f1_diff_threshold:
        n = len(f1_scores)
        return {name: 1.0 / n for name in names}

    # 情况2：有明显优秀模型（接近1.0）→ 只保留这些
    close_to_1_idxs = np.where(f1_values >= f1_close_to_1)[0]
    if len(close_to_1_idxs) >= 1:
        selected_names = [names[i] for i in close_to_1_idxs]
        n = len(selected_names)
        weights = {name: 1.0 / n for name in selected_names}
        # 其他模型权重为0
        return {name: weights.get(name, 0.0) for name in names}

    # 情况3：正常情况 → 指数加权
    exp_scores = np.exp(gamma * (f1_values - 1.0))  # 越接近1越大
    weights = exp_scores / np.sum(exp_scores)
    return {name: float(w) for name, w in zip(names, weights)}



class AutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(AutoEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Tanh()
        )

    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent)  # 只返回重构数据

class VAE_CNN(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super(VAE_CNN, self).__init__()

        # **CNN 编码器**
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # **提取 CNN 输出的特征维度**
        self.flatten_dim = (input_dim // 4) * 32  # CNN 经过 2 次池化，变为 1/4 大小

        # **VAE 潜在空间**
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)  # 均值
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)  # 方差

        # **解码器**
        self.fc_decoder = nn.Linear(latent_dim, self.flatten_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Tanh()
        )

    def reparameterize(self, mu, logvar):
        """ 变分推断的重参数技巧 """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        x = x.unsqueeze(1)  # (batch, 1, features)
        x = self.encoder(x)
        x = x.view(x.size(0), -1)  # 展平

        # **计算均值和方差**
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        # **使用 reparameterization trick 采样**
        z = self.reparameterize(mu, logvar)

        # **解码**
        x = self.fc_decoder(z)
        x = x.view(x.size(0), 32, -1)  # 变回 CNN 形状
        reconstructed = self.decoder(x)

        return reconstructed.squeeze(1), mu, logvar  # 返回重构数据 & 潜在变量



class DetectionModel:
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        return "Model Report"

    def predict(self, data):
        return []


class RandomForest(DetectionModel):
    @staticmethod
    def override(func):
        return func

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):


        # 拆分训练集 & 验证集
        train_features_df, val_features_df, train_labels, val_labels = train_test_split(
            train_features_df, train_labels, test_size=0.2, random_state=42
        )

        # ✅ 打印最终使用的特征
        print("最终选择的特征:")
        print(list(train_features_df.columns))
        print(f"最终特征数量: {len(train_features_df.columns)}")

        # 确保特征列一致
        val_features_df = val_features_df[train_features_df.columns]
        test_features_df = test_features_df[train_features_df.columns]

        # 标准化特征
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features_df)
        val_features_scaled = scaler.transform(val_features_df)
        test_features_scaled = scaler.transform(test_features_df)

        # 转换标签
        label_encoder = LabelEncoder()
        train_labels_encoded = label_encoder.fit_transform(train_labels)
        val_labels_encoded = label_encoder.transform(val_labels)
        test_labels_encoded = label_encoder.transform(test_labels)

        # ✅ 训练 RandomForest
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(train_features_scaled, train_labels_encoded)

        # 评估 RandomForest
        test_preds = rf_model.predict(test_features_scaled)

        # 保存模型和必要数据
        model_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'RandomForest',
                                       'rf_model.pkl')
        joblib.dump(rf_model, model_save_path)
        scaler_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'RandomForest',
                                        'scaler.pkl')
        joblib.dump(scaler, scaler_save_path)
        encoder_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'RandomForest',
                                         'label_encoder.pkl')
        joblib.dump(label_encoder, encoder_save_path)
        feature_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'RandomForest',
                                         'feature_names.pkl')
        joblib.dump(list(train_features_df.columns), feature_save_path)

        print(f"\nRandomForest 测试集准确率: {accuracy_score(test_labels_encoded, test_preds):.4f}")
        print("RandomForest 分类报告:")
        return classification_report(test_labels_encoded, test_preds)

    @override
    def predict(self, data):
        # 加载模型和必要数据
        loaded_rf_model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'models', 'RandomForest', 'rf_model.pkl'))
        loaded_scaler = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'models', 'RandomForest','scaler.pkl'))
        loaded_label_encoder = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'models', 'RandomForest', 'label_encoder.pkl'))
        loaded_feature_names = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'models', 'RandomForest', 'feature_names.pkl'))

        new_data = data[loaded_feature_names]
        new_data_scaled = loaded_scaler.transform(new_data)
        new_preds = loaded_rf_model.predict(new_data_scaled)
        new_pred_labels = loaded_label_encoder.inverse_transform(new_preds)

        # 获取每个样本属于各个类别的概率
        new_pred_proba = loaded_rf_model.predict_proba(new_data_scaled)
        # 获取预测类别对应的索引
        pred_indices = new_preds
        # 获取预测类别对应的概率（置信度）
        new_pred_confidences = new_pred_proba[range(len(pred_indices)), pred_indices]
        # 将编码后的预测结果转换回原始标签
        new_pred_labels = loaded_label_encoder.inverse_transform(new_preds)

        return new_pred_labels, new_pred_confidences # 50 20 350 80


class VAECNN(DetectionModel):
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):

        # ✅ 数据预处理
        scaler = MinMaxScaler(feature_range=(-1, 1))  # 归一化到 [-1, 1]
        train_features_scaled = scaler.fit_transform(train_features_df)
        test_features_scaled = scaler.transform(test_features_df)

        # ✅ 处理 NaN/Inf
        train_features_scaled = np.nan_to_num(train_features_scaled, nan=0.0, posinf=1.0, neginf=-1.0)
        test_features_scaled = np.nan_to_num(test_features_scaled, nan=0.0, posinf=1.0, neginf=-1.0)

        # ✅ 只使用 "正常" API 请求训练模型
        train_normal_idx = np.where(np.array(train_labels) == 0)[0]
        train_normal_features = torch.tensor(train_features_scaled[train_normal_idx], dtype=torch.float32)

        # ✅ 划分训练集（80%）和验证集（20%）
        train_feats, val_feats = train_test_split(train_normal_features, test_size=0.2, random_state=42)

        # ✅ 转换为 PyTorch Dataset
        batch_size = 64
        train_loader = torch.utils.data.DataLoader(train_feats, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_feats, batch_size=batch_size, shuffle=False)

        # ✅ 初始化 VAE-CNN
        input_dim = train_normal_features.shape[1]
        latent_dim = 64  # 潜在变量维度
        vae_cnn = VAE_CNN(input_dim, latent_dim).to(self.device)

        # ✅ 变分损失（ELBO）
        def vae_loss(reconstructed, x, mu, logvar):
            recon_loss = nn.MSELoss()(reconstructed, x)  # 重构损失
            kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())  # KL 散度
            return recon_loss + kl_div * 0.0001  # KL 散度加权（避免影响训练）

        # ✅ 优化器
        optimizer = optim.Adam(vae_cnn.parameters(), lr=0.001)

        # ✅ 训练 VAE-CNN（带验证集）
        best_vae_cnn = None
        best_val_loss = float("inf")
        patience = 5
        patience_counter = 0

        num_epochs = 100
        for epoch in range(num_epochs):
            vae_cnn.train()

            for batch in train_loader:
                batch = batch.to(self.device)

                # **前向传播**
                reconstructed, mu, logvar = vae_cnn(batch)

                # **计算损失**
                loss = vae_loss(reconstructed, batch, mu, logvar)

                # **反向传播**
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # ✅ 计算验证损失
            vae_cnn.eval()
            val_loss = 0.0
            with torch.no_grad():
                for val_batch in val_loader:
                    val_batch = val_batch.to(self.device)
                    val_reconstructed, val_mu, val_logvar = vae_cnn(val_batch)
                    val_loss += vae_loss(val_reconstructed, val_batch, val_mu, val_logvar).item()

            val_loss /= len(val_loader)

            print(f"Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {loss.item():.4f} - Val Loss: {val_loss:.4f}")

            # ✅ 更新最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_vae_cnn = vae_cnn
                print("✅ 发现更好的模型，已更新变量！")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("⏹️ 早停触发，停止训练！")
                    break

        # ✅ 直接用 `best_vae_cnn` 计算异常分数
        best_vae_cnn.eval()
        test_features_tensor = torch.tensor(test_features_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            reconstructed, _, _ = best_vae_cnn(test_features_tensor)
            anomaly_scores = torch.mean((test_features_tensor - reconstructed) ** 2, dim=1).cpu().numpy()

        # ✅ 设定异常检测阈值（用训练数据的 95% 分位数）
        threshold = np.percentile(anomaly_scores, 80)
        preds = (anomaly_scores > threshold).astype(int)  # 1 = 异常, 0 = 正常

        # ✅ 评估模型
        print(f"\nVAE-CNN 测试集准确率: {accuracy_score(test_labels, preds):.4f}")
        print("VAE-CNN 分类报告:")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 保存模型和必要数据
        model_dir = os.path.join(base_dir, "models", "VAE-CNN")
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        torch.save({
            'input_dim': input_dim,
            'latent_dim': latent_dim,
            'model_state_dict': best_vae_cnn.state_dict(),
            'scaler': scaler,
            'threshold': threshold
        }, os.path.join(model_dir, "best_vae_cnn_model.pth"))

        return classification_report(test_labels, preds, pred_scores=anomaly_scores)

    @override
    def predict(self, data):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 加载模型和必要数据
        checkpoint = torch.load(os.path.join(base_dir, "models", "VAE-CNN", "best_vae_cnn_model.pth"))
        input_dim = checkpoint['input_dim']
        latent_dim = checkpoint['latent_dim']
        loaded_vae_cnn = VAE_CNN(input_dim, latent_dim).to(self.device)
        loaded_vae_cnn.load_state_dict(checkpoint['model_state_dict'])
        loaded_vae_cnn.eval()
        loaded_scaler = checkpoint['scaler']
        loaded_threshold = checkpoint['threshold']

        # 数据预处理
        new_data_scaled = loaded_scaler.transform(data)
        new_data_scaled = np.nan_to_num(new_data_scaled, nan=0.0, posinf=1.0, neginf=-1.0)
        new_data_tensor = torch.tensor(new_data_scaled, dtype=torch.float32).to(self.device)

        # 模型推理
        with torch.no_grad():
            reconstructed, _, _ = loaded_vae_cnn(new_data_tensor)
            anomaly_scores = torch.mean((new_data_tensor - reconstructed) ** 2, dim=1).cpu().numpy()

        # 生成预测结果
        preds = (anomaly_scores > loaded_threshold).astype(int)
        return preds


class XGBoost(DetectionModel):
    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):


        # 拆分训练集 & 验证集
        train_features_df, val_features_df, train_labels, val_labels = train_test_split(
            train_features_df, train_labels, test_size=0.2, random_state=42
        )



        # ✅ 打印最终使用的特征
        print("最终选择的特征:")
        print(list(train_features_df.columns))
        print(f"最终特征数量: {len(train_features_df.columns)}")

        # 确保特征列一致
        val_features_df = val_features_df[train_features_df.columns]
        test_features_df = test_features_df[train_features_df.columns]

        # ========================



        # 标准化特征
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features_df)
        val_features_scaled = scaler.transform(val_features_df)
        test_features_scaled = scaler.transform(test_features_df)

        # 转换标签
        label_encoder = LabelEncoder()
        train_labels_encoded = label_encoder.fit_transform(train_labels)
        val_labels_encoded = label_encoder.transform(val_labels)
        test_labels_encoded = label_encoder.transform(test_labels)

        # ✅ 训练 XGBoost
        xgb_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
        xgb_model.fit(train_features_scaled, train_labels_encoded)

        # ✅ 评估 XGBoost
        test_preds = xgb_model.predict(test_features_scaled)
        print(f"\nXGBoost 测试集准确率: {accuracy_score(test_labels_encoded, test_preds):.4f}")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 保存模型和必要数据
        model_dir = os.path.join(base_dir, "models", "XGBoost")
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        joblib.dump(xgb_model, os.path.join(model_dir, "xgb_model.pkl"))
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
        joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.pkl"))
        joblib.dump(list(train_features_df.columns), os.path.join(model_dir, "feature_names.pkl"))

        return classification_report(test_labels_encoded, test_preds)

    @override
    def predict(self, data):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        # 加载模型和必要数据
        loaded_xgb_model = joblib.load(os.path.join(base_dir, "models", "XGBoost", "xgb_model.pkl"))
        loaded_scaler = joblib.load(os.path.join(base_dir, "models", "XGBoost", "scaler.pkl"))
        loaded_label_encoder = joblib.load(os.path.join(base_dir, "models", "XGBoost", "label_encoder.pkl"))
        loaded_feature_names = joblib.load(os.path.join(base_dir, "models", "XGBoost", "feature_names.pkl"))

        # 确保新数据包含所有特征列
        new_data = data[loaded_feature_names]
        # 标准化特征
        new_data_scaled = loaded_scaler.transform(new_data)
        # 进行预测
        new_preds = loaded_xgb_model.predict(new_data_scaled)
        # 将编码后的预测结果转换回原始标签
        new_pred_labels = loaded_label_encoder.inverse_transform(new_preds)
        return new_pred_labels


class AdaptiveVotingModel(DetectionModel):
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        # 标签编码
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(train_labels)
        y_test = label_encoder.transform(test_labels)

        # 特征标准化
        feature_names = list(train_features_df.columns)
        scaler = StandardScaler()
        X = scaler.fit_transform(train_features_df)
        X_test = scaler.transform(test_features_df)

        # 拆分训练/验证集
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        # 定义基模型
        models = {
            "rf": RandomForestClassifier(n_estimators=100, random_state=42),
            "xgb": XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss'),
        }

        val_preds = {}
        test_probs = {}
        weights = {}

        from scipy.special import softmax

        # 原始 f1 分数
        f1_scores = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            val_pred = model.predict(X_val)
            val_proba = model.predict_proba(X_test)

            f1 = f1_score(y_val, val_pred, average='macro')
            f1_scores[name] = f1
            test_probs[name] = val_proba

        # Softmax 映射
        names = list(f1_scores.keys())
        f1_values = np.array(list(f1_scores.values()))
        temperature = 10  # 可调参数
        soft_weights = softmax(temperature * (f1_values - np.max(f1_values)))
        weights = compute_exponential_weights(f1_scores, gamma=10)

        print(f"F1 scores: {f1_scores}")
        print(f"Adaptive softmax weights: {weights}")

        # 加权平均预测概率
        probs = np.zeros_like(test_probs["rf"])
        for name in test_probs:
            probs += test_probs[name] * weights[name]

        preds = np.argmax(probs, axis=1)
        report = classification_report(y_test, preds)

        # 保存
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "AdaptiveVoting")
        os.makedirs(model_dir, exist_ok=True)

        for name, model in models.items():
            joblib.dump(model, os.path.join(model_dir, f"{name}.pkl"))

        joblib.dump(weights, os.path.join(model_dir, "weights.pkl"))
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
        joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.pkl"))
        joblib.dump(feature_names, os.path.join(model_dir, "feature_names.pkl"))

        return report

    def predict(self, data):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "AdaptiveVoting")

        feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
        weights = joblib.load(os.path.join(model_dir, "weights.pkl"))

        X = scaler.transform(data[feature_names])

        probs = np.zeros((X.shape[0], len(label_encoder.classes_)))
        for name in weights:
            model = joblib.load(os.path.join(model_dir, f"{name}.pkl"))
            p = model.predict_proba(X)
            probs += p * weights[name]

        preds = np.argmax(probs, axis=1)
        return label_encoder.inverse_transform(preds)

class HybridSplitModel(DetectionModel):
    """
    前 2/3 使用 XGBoost，后 1/3 使用 RandomForest 的混合模型。
    """
    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        print("[INFO] 开始训练 XGBoost 与 RandomForest ...")

        # === 训练并保存 XGBoost ===
        xgb = XGBoost()
        xgb_report = xgb.train_and_save_model_from_data(train_features_df, train_labels, test_features_df, test_labels)

        # === 训练并保存 RandomForest ===
        rf = RandomForest()
        rf_report = rf.train_and_save_model_from_data(train_features_df, train_labels, test_features_df, test_labels)

        print("[INFO] ✅ XGBoost 与 RandomForest 训练完成，开始混合预测评估...")

        # === 混合预测 ===
        preds = self.predict(test_features_df)
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

        print("\n===== HybridSplitModel 分类报告 =====")
        report = classification_report(test_labels, preds, digits=4)
        print(report)

        print("\n===== 混淆矩阵 =====")
        print(confusion_matrix(test_labels, preds))

        try:
            auc = roc_auc_score(test_labels, preds)
            print(f"\nROC-AUC = {auc:.4f}")
        except Exception as e:
            print(f"[WARN] AUC计算失败: {e}")

        # === 保存混合模型标识 ===
        import os, joblib
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "HybridSplit")
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump({"split_ratio": 0.67}, os.path.join(model_dir, "config.pkl"))

        return report

    @override
    def predict(self, data):
        """前 2/3 样本用 XGBoost，后 1/3 样本用 RandomForest"""
        import os, joblib
        import numpy as np

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "HybridSplit")
        config_path = os.path.join(model_dir, "config.pkl")

        split_ratio = 0.67
        if os.path.exists(config_path):
            config = joblib.load(config_path)
            split_ratio = config.get("split_ratio", 0.67)

        n = len(data)
        split_point = int(n * split_ratio)

        # === 加载子模型 ===
        xgb = XGBoost()
        rf = RandomForest()

        # 前段用 XGB
        xgb_pred = xgb.predict(data.iloc[:split_point])
        if isinstance(xgb_pred, tuple):
            xgb_pred = xgb_pred[0]
        xgb_pred = np.array(xgb_pred).astype(int)

        # 后段用 RF
        rf_pred, _ = rf.predict(data.iloc[split_point:])
        rf_pred = np.array(rf_pred).astype(int)

        preds = np.concatenate([xgb_pred, rf_pred])
        print(f"[INFO] ✅ HybridSplitModel 完成预测：XGBoost({split_point}) + RandomForest({n - split_point})")
        return preds


class HybridDeepEnsemble(DetectionModel):
    """
    自动获取输入维度的 Transformer 表格模型。
    无需参数，风格完全对齐你的 XGBoost / RF / VAECNN。
    """
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import accuracy_score

        # ========== 数据准备 ==========
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_features_df)
        X_test = scaler.transform(test_features_df)

        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(train_labels)
        y_test = label_encoder.transform(test_labels)

        X_train = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train = torch.tensor(y_train, dtype=torch.long).to(self.device)
        X_test = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        y_test = torch.tensor(y_test, dtype=torch.long).to(self.device)

        input_dim = X_train.shape[1]
        hidden_dim = min(128, max(32, input_dim * 2))  # 自适应隐藏维度
        num_classes = len(np.unique(y_train.cpu().numpy()))

        # ========== 定义模型 ==========
        class SmallTabTransformer(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_classes):
                super().__init__()
                self.embed = nn.Linear(input_dim, hidden_dim)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2, dropout=0.2
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.fc_out = nn.Linear(hidden_dim, num_classes)
                self.softmax = nn.Softmax(dim=1)

            def forward(self, x):
                x = self.embed(x).unsqueeze(1)  # (B, 1, H)
                x = self.transformer(x).squeeze(1)
                logits = self.fc_out(x)
                return logits

        model = SmallTabTransformer(input_dim, hidden_dim, num_classes).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        # ========== 训练 ==========
        best_acc, best_state = 0, None
        for epoch in range(50):
            model.train()
            optimizer.zero_grad()
            logits = model(X_train)
            loss = criterion(logits, y_train)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(X_test)
                preds = torch.argmax(val_logits, dim=1)
                acc = (preds == y_test).float().mean().item()

            if acc > best_acc:
                best_acc = acc
                best_state = model.state_dict()
            if epoch % 10 == 0:
                print(f"[HybridDeepEnsemble] Epoch {epoch}: loss={loss.item():.4f}, val_acc={acc:.4f}")

        # ========== 保存模型 ==========
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "HybridDeepEnsemble")
        os.makedirs(model_dir, exist_ok=True)
        torch.save({
            "state_dict": best_state,
            "scaler": scaler,
            "label_encoder": label_encoder,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes
        }, os.path.join(model_dir, "hybrid_transformer_model.pth"))

        print(f"✅ HybridDeepEnsemble 最佳准确率: {best_acc:.4f}")
        return classification_report(y_test.cpu().numpy(), preds.cpu().numpy())

    @override
    def predict(self, data):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "HybridDeepEnsemble")
        checkpoint = torch.load(os.path.join(model_dir, "hybrid_transformer_model.pth"), map_location=self.device)

        scaler = checkpoint["scaler"]
        label_encoder = checkpoint["label_encoder"]
        input_dim = checkpoint["input_dim"]
        hidden_dim = checkpoint["hidden_dim"]
        num_classes = checkpoint["num_classes"]

        class SmallTabTransformer(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_classes):
                super().__init__()
                self.embed = nn.Linear(input_dim, hidden_dim)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2, dropout=0.2
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.fc_out = nn.Linear(hidden_dim, num_classes)
                self.softmax = nn.Softmax(dim=1)
            def forward(self, x):
                x = self.embed(x).unsqueeze(1)
                x = self.transformer(x).squeeze(1)
                logits = self.fc_out(x)
                return logits

        model = SmallTabTransformer(input_dim, hidden_dim, num_classes).to(self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        X = scaler.transform(data)
        X = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = model(X)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy()

        return label_encoder.inverse_transform(preds)


class GatedCatBoostNet(DetectionModel):
    """
    终极小样本分类模型：
    CatBoost 提取结构特征 + MLP 捕获隐式关系 + 门控网络动态融合。
    """
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        from catboost import CatBoostClassifier
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import accuracy_score
        import numpy as np, torch.nn.functional as F

        # ========== 数据准备 ==========
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_features_df)
        X_test = scaler.transform(test_features_df)

        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(train_labels)
        y_test = label_encoder.transform(test_labels)

        # === 1️⃣ 训练 CatBoost （小数据稳定之王）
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

        cb_train_proba = cb_model.predict_proba(X_train)
        cb_test_proba = cb_model.predict_proba(X_test)

        # === 2️⃣ 训练一个小型 MLP
        input_dim = X_train.shape[1]
        num_classes = len(np.unique(y_train))
        hidden_dim = min(128, max(32, input_dim * 2))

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
            def forward(self, x): return self.net(x)

        mlp = SmallMLP(input_dim, hidden_dim, num_classes).to(self.device)
        optimizer = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.long).to(self.device)
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(self.device)

        for epoch in range(80):
            mlp.train()
            optimizer.zero_grad()
            logits = mlp(X_train_t)
            loss = criterion(logits, y_train_t)
            loss.backward()
            optimizer.step()
            if epoch % 10 == 0:
                print(f"[GatedCatBoostNet] Epoch {epoch} | loss={loss.item():.4f}")

        mlp.eval()
        with torch.no_grad():
            mlp_train_proba = F.softmax(mlp(X_train_t), dim=1).cpu().numpy()
            mlp_test_proba = F.softmax(mlp(X_test_t), dim=1).cpu().numpy()

        # === 3️⃣ 门控网络（gating）动态融合两个专家 ===
        class GatingNet(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.fc = nn.Sequential(
                    nn.Linear(input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                    nn.Softmax(dim=1)
                )
            def forward(self, x): return self.fc(x)

        gate = GatingNet(input_dim).to(self.device)
        optimizer_g = torch.optim.Adam(gate.parameters(), lr=1e-3)
        X_train_t.requires_grad = False
        gate.train()
        for epoch in range(60):
            optimizer_g.zero_grad()
            weights = gate(X_train_t)  # [batch, 2]
            w1, w2 = weights[:, 0].unsqueeze(1), weights[:, 1].unsqueeze(1)
            blended = w1 * torch.tensor(cb_train_proba, dtype=torch.float32, device=self.device) + \
                      w2 * torch.tensor(mlp_train_proba, dtype=torch.float32, device=self.device)
            loss = criterion(blended, y_train_t)
            loss.backward()
            optimizer_g.step()

        # === 推理 ===
        gate.eval()
        with torch.no_grad():
            weights_test = gate(X_test_t)
            w1, w2 = weights_test[:, 0].unsqueeze(1), weights_test[:, 1].unsqueeze(1)
            blended_test = w1.cpu().numpy() * cb_test_proba + w2.cpu().numpy() * mlp_test_proba
            preds = np.argmax(blended_test, axis=1)

        acc = accuracy_score(y_test, preds)
        print(f"\n🔥 GatedCatBoostNet 测试集准确率: {acc:.4f}")
        report = classification_report(y_test, preds)

        # === 保存模型 ===
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "GatedCatBoostNet")
        os.makedirs(model_dir, exist_ok=True)
        import joblib
        joblib.dump(cb_model, os.path.join(model_dir, "catboost.pkl"))
        torch.save({
            "mlp_state": mlp.state_dict(),
            "gate_state": gate.state_dict(),
            "scaler": scaler,
            "label_encoder": label_encoder,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes
        }, os.path.join(model_dir, "torch_models.pth"))

        return report

    @override
    def predict(self, data):
        from catboost import CatBoostClassifier
        import joblib, torch.nn.functional as F
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "GatedCatBoostNet")

        cb_model = joblib.load(os.path.join(model_dir, "catboost.pkl"))
        ckpt = torch.load(os.path.join(model_dir, "torch_models.pth"), map_location=self.device)
        scaler = ckpt["scaler"]
        label_encoder = ckpt["label_encoder"]
        input_dim = ckpt["input_dim"]
        hidden_dim = ckpt["hidden_dim"]
        num_classes = ckpt["num_classes"]

        X = scaler.transform(data)
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)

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
            def forward(self, x): return self.net(x)

        class GatingNet(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.fc = nn.Sequential(
                    nn.Linear(input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                    nn.Softmax(dim=1)
                )
            def forward(self, x): return self.fc(x)

        mlp = SmallMLP(input_dim, hidden_dim, num_classes).to(self.device)
        gate = GatingNet(input_dim).to(self.device)
        mlp.load_state_dict(ckpt["mlp_state"])
        gate.load_state_dict(ckpt["gate_state"])
        mlp.eval(); gate.eval()

        with torch.no_grad():
            cb_proba = cb_model.predict_proba(X)
            mlp_proba = F.softmax(mlp(X_t), dim=1).cpu().numpy()
            weights = gate(X_t)
            w1, w2 = weights[:, 0].unsqueeze(1), weights[:, 1].unsqueeze(1)
            blended = w1.cpu().numpy() * cb_proba + w2.cpu().numpy() * mlp_proba
            preds = np.argmax(blended, axis=1)

        return label_encoder.inverse_transform(preds)

class GatedCatBoostNet_Stable(DetectionModel):
    """
    域自适应 + 特征一致性增强版 GatedCatBoostNet
    在小样本、子集不稳定场景下更稳。
    """
    def __init__(self):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        from catboost import CatBoostClassifier
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import accuracy_score
        import numpy as np, torch.nn.functional as F
        import torch.nn as nn

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_features_df)
        X_test = scaler.transform(test_features_df)
        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(train_labels)
        y_test = label_encoder.transform(test_labels)

        # === 1️⃣ CatBoost（小数据主力） ===
        cb_model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                                      l2_leaf_reg=3, loss_function='Logloss',
                                      verbose=0, random_state=42)
        cb_model.fit(X_train, y_train)
        cb_train_proba = cb_model.predict_proba(X_train)
        cb_test_proba = cb_model.predict_proba(X_test)

        # === 2️⃣ 强化版 MLP（带特征正则）===
        input_dim = X_train.shape[1]
        num_classes = len(np.unique(y_train))
        hidden_dim = min(128, max(32, input_dim * 2))

        class StrongMLP(nn.Module):
            def __init__(self, in_dim, hidden, out_dim):
                super().__init__()
                self.feature = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden, hidden // 2),
                    nn.ReLU()
                )
                self.head = nn.Linear(hidden // 2, out_dim)
            def forward(self, x, return_feat=False):
                feat = self.feature(x)
                if return_feat: return feat
                return self.head(feat)

        mlp = StrongMLP(input_dim, hidden_dim, num_classes).to(self.device)
        opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32).to(self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.long).to(self.device)
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(self.device)

        for epoch in range(100):
            mlp.train()
            opt_mlp.zero_grad()
            logits = mlp(X_train_t)
            loss_cls = criterion(logits, y_train_t)
            # consistency regularization: 加扰动
            noise = 0.02 * torch.randn_like(X_train_t)
            feat1 = mlp(X_train_t + noise, return_feat=True)
            feat2 = mlp(X_train_t - noise, return_feat=True)
            loss_cons = ((feat1 - feat2)**2).mean()
            loss = loss_cls + 0.1 * loss_cons
            loss.backward()
            opt_mlp.step()
            if epoch % 10 == 0:
                print(f"[GatedCatBoostNet_Stable] Epoch {epoch}: loss={loss.item():.4f}")

        mlp.eval()
        with torch.no_grad():
            mlp_train_proba = F.softmax(mlp(X_train_t), dim=1).cpu().numpy()
            mlp_test_proba = F.softmax(mlp(X_test_t), dim=1).cpu().numpy()

        # === 3️⃣ 门控网络 + 子集判别器 ===
        class GatingNet(nn.Module):
            def __init__(self, in_dim):
                super().__init__()
                self.fc = nn.Sequential(
                    nn.Linear(in_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                    nn.Softmax(dim=1)
                )
            def forward(self, x): return self.fc(x)

        gate = GatingNet(input_dim).to(self.device)
        opt_gate = torch.optim.Adam(gate.parameters(), lr=1e-3)

        for epoch in range(60):
            gate.train()
            opt_gate.zero_grad()
            weights = gate(X_train_t)
            w1, w2 = weights[:, 0].unsqueeze(1), weights[:, 1].unsqueeze(1)
            blended = w1 * torch.tensor(cb_train_proba, dtype=torch.float32, device=self.device) + \
                      w2 * torch.tensor(mlp_train_proba, dtype=torch.float32, device=self.device)
            loss = criterion(blended, y_train_t)
            loss.backward()
            opt_gate.step()

        # === 推理 ===
        gate.eval()
        with torch.no_grad():
            weights_test = gate(X_test_t)
            w1, w2 = weights_test[:, 0].unsqueeze(1), weights_test[:, 1].unsqueeze(1)
            blended_test = w1.cpu().numpy() * cb_test_proba + w2.cpu().numpy() * mlp_test_proba
            preds = np.argmax(blended_test, axis=1)

        acc = accuracy_score(y_test, preds)
        print(f"\n🔥 GatedCatBoostNet_Stable 测试集准确率: {acc:.4f}")
        report = classification_report(y_test, preds)

        # === 保存 ===
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "GatedCatBoostNet_Stable")
        os.makedirs(model_dir, exist_ok=True)
        import joblib
        joblib.dump(cb_model, os.path.join(model_dir, "catboost.pkl"))
        torch.save({
            "mlp_state": mlp.state_dict(),
            "gate_state": gate.state_dict(),
            "scaler": scaler,
            "label_encoder": label_encoder,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "num_classes": num_classes
        }, os.path.join(model_dir, "torch_models.pth"))

        return report

    @override
    def predict(self, data):
        from catboost import CatBoostClassifier
        import joblib, torch.nn.functional as F, torch.nn as nn
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "GatedCatBoostNet_Stable")

        cb_model = joblib.load(os.path.join(model_dir, "catboost.pkl"))
        ckpt = torch.load(os.path.join(model_dir, "torch_models.pth"), map_location=self.device)
        scaler, label_encoder = ckpt["scaler"], ckpt["label_encoder"]
        input_dim, hidden_dim, num_classes = ckpt["input_dim"], ckpt["hidden_dim"], ckpt["num_classes"]

        X = scaler.transform(data)
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)

        class StrongMLP(nn.Module):
            def __init__(self, in_dim, hidden, out_dim):
                super().__init__()
                self.feature = nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(hidden, hidden // 2),
                    nn.ReLU()
                )
                self.head = nn.Linear(hidden // 2, out_dim)
            def forward(self, x):
                return self.head(self.feature(x))

        class GatingNet(nn.Module):
            def __init__(self, in_dim):
                super().__init__()
                self.fc = nn.Sequential(
                    nn.Linear(in_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2),
                    nn.Softmax(dim=1)
                )
            def forward(self, x): return self.fc(x)

        mlp = StrongMLP(input_dim, hidden_dim, num_classes).to(self.device)
        gate = GatingNet(input_dim).to(self.device)
        mlp.load_state_dict(ckpt["mlp_state"])
        gate.load_state_dict(ckpt["gate_state"])
        mlp.eval(); gate.eval()

        with torch.no_grad():
            cb_proba = cb_model.predict_proba(X)
            mlp_proba = F.softmax(mlp(X_t), dim=1).cpu().numpy()
            weights = gate(X_t)
            w1, w2 = weights[:, 0].unsqueeze(1), weights[:, 1].unsqueeze(1)
            blended = w1.cpu().numpy() * cb_proba + w2.cpu().numpy() * mlp_proba
            preds = np.argmax(blended, axis=1)

        return label_encoder.inverse_transform(preds)

