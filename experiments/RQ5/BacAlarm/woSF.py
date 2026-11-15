import os
import datetime
import pandas as pd
from woSF_feature import APP_FEATURES
from DetectionModel import RandomForest, VAECNN, XGBoost, GatedCatBoostNet,HybridDeepEnsemble
from Dynamtic_Feature_Extraction import FeatureExtractor
from GPTseq import train_sequence_model, compute_anomaly_feature_for_dataset

# ==== 参数设置 ====
proj = os.getenv("BACALARM_PROJECT", "memos")
simulation = os.getenv("BACALARM_SIMULATION", "BACAlarm")
model_name = os.getenv("BACALARM_MODEL", "Heterogeneous")

# ==== 检测模型注册 ====
DETECTION_MODELS = {
    'RandomForest': RandomForest(),
    'XGBoost': XGBoost(),
    'Anomaly': VAECNN(),
    'Heterogeneous': GatedCatBoostNet(),
}

# ==== 路径设置 ====
base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, 'train_data', f'{proj}', f'{simulation}.csv')
test_path = os.path.join(base_dir, 'Test_Traffic', f'{proj}', f'{proj}.csv')

# ==== 输出报告路径 ====
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")
report_filename = os.path.join(base_dir, 'result', f"{proj}_{simulation}_{model_name}_{timestamp}.txt")


# ==========================================================
# 🔹 Step 2. 提取统计特征
# ==========================================================
print(f"[INFO] 正在提取训练与测试统计特征：{train_path} / {test_path}")
train_extractor = FeatureExtractor(train_path, features=APP_FEATURES)
test_extractor = FeatureExtractor(test_path, features=APP_FEATURES)
train_features_df, train_labels = train_extractor.get_features()
test_features_df, test_labels = test_extractor.get_features()


# ==========================================================
# 🔹 Step 4. 对齐特征并训练检测模型
# ==========================================================
test_columns = test_features_df.columns
train_features_df = train_features_df.reindex(columns=test_columns, fill_value=0)
test_features_df = test_features_df.reindex(columns=test_columns, fill_value=0)

model = DETECTION_MODELS[model_name]
print(f"[INFO] 正在使用模型 {model_name} 进行训练与测试...")

result = model.train_and_save_model_from_data(train_features_df, train_labels,
                                              test_features_df, test_labels)
print(result)

# ==========================================================
# 🔹 Step 5. 写入结果报告
# ==========================================================
os.makedirs(os.path.dirname(report_filename), exist_ok=True)
with open(report_filename, 'w', encoding='utf-8') as f:
    f.write(f"{model_name} 测试结果\n")
    f.write(str(result))

print(f"[INFO] 测试完成！报告已保存到：{report_filename}")
