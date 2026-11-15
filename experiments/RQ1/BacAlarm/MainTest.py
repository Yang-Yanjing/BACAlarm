import os
import datetime
import pandas as pd
from Complete_feature import APP_FEATURES
from DetectionModel import RandomForest, VAECNN, XGBoost, GatedCatBoostNet, HybridDeepEnsemble
from Dynamtic_Feature_Extraction import FeatureExtractor
from GPTseq import train_sequence_model, compute_anomaly_feature_for_dataset

# ==== 参数设置 ====
APISetIndices = range(1, 9)  # APISetIndex 1 to 8
test_types = ['Malicious', 'Exploited']  # 测试类型
model_name = 'Heterogeneous'  # 只测试这个模型

# ==== 检测模型注册 ====
DETECTION_MODELS = {
    'Heterogeneous': GatedCatBoostNet(),
    'xgb' : XGBoost()
}

# ==== 基础路径 ====
base_dir = os.path.dirname(os.path.abspath(__file__))
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")

# ==========================================================
# 🔁 主循环：只测试 Heterogeneous 模型
# ==========================================================
model_dir = os.path.join(base_dir, 'result', model_name)
os.makedirs(model_dir, exist_ok=True)

for APISetIndex in APISetIndices:
    for test_type in test_types:

        # 根据索引选择 app
        proj = 'humhub' if APISetIndex < 6 else 'memos'
        simulation = test_type
        app = proj

        # === 数据路径 ===
        train_path = os.path.join(base_dir, 'train_data', app, f'{app}.csv')
        test_path = os.path.join(base_dir, 'test_data', f'APISet{APISetIndex}', f'{test_type}.csv')

        # === 报告路径 ===
        report_filename = os.path.join(model_dir, f"{proj}_APISet{APISetIndex}_{test_type}_{model_name}_{timestamp}.txt")

        print(f"\n========== 🚀 开始测试 {proj} | APISet{APISetIndex} | {test_type} | {model_name} ==========")

        # ==========================================================
        # Step 1. 训练序列异常预测模型
        # ==========================================================
        print(f"[INFO] 正在训练序列异常预测模型（GPT基线）...")
        train_sequence_model(train_path, proj=proj, simulation=simulation, epochs=10)

        # ==========================================================
        # Step 2. 提取统计特征
        # ==========================================================
        print(f"[INFO] 提取统计特征：{train_path} / {test_path}")
        train_extractor = FeatureExtractor(train_path, features=APP_FEATURES)
        test_extractor = FeatureExtractor(test_path, features=APP_FEATURES)
        train_features_df, train_labels = train_extractor.get_features()
        test_features_df, test_labels = test_extractor.get_features()

        # ==========================================================
        # Step 3. 计算序列异常特征
        # ==========================================================
        print(f"[INFO] 计算序列异常特征并拼接...")
        train_df_raw = pd.read_csv(train_path)
        test_df_raw = pd.read_csv(test_path)

        train_seq_feature = compute_anomaly_feature_for_dataset(train_df_raw, base_dir=base_dir, project=proj)
        test_seq_feature = compute_anomaly_feature_for_dataset(test_df_raw, base_dir=base_dir, project=proj)

        train_features_df["seq_anomaly_score"] = train_seq_feature["seq_anomaly_score"].values
        test_features_df["seq_anomaly_score"] = test_seq_feature["seq_anomaly_score"].values

        print(f"[INFO] ✅ 已拼接序列异常特征，最终特征维度: {train_features_df.shape[1]}")

        # ==========================================================
        # Step 4. 对齐特征并训练检测模型
        # ==========================================================
        test_columns = test_features_df.columns
        train_features_df = train_features_df.reindex(columns=test_columns, fill_value=0)
        test_features_df = test_features_df.reindex(columns=test_columns, fill_value=0)

        model = DETECTION_MODELS[model_name]
        print(f"[INFO] 使用模型 {model_name} 进行训练与测试...")

        result = model.train_and_save_model_from_data(
            train_features_df, train_labels, test_features_df, test_labels
        )

        # ==========================================================
        # Step 5. 写入结果报告
        # ==========================================================
        os.makedirs(os.path.dirname(report_filename), exist_ok=True)
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(f"{model_name} 测试结果\n")
            f.write(str(result))

        print(f"[INFO] ✅ 测试完成，报告已保存：{report_filename}")

print("\n🎯 全部 Heterogeneous 模型测试循环完成！")
