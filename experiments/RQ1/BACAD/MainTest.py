import os
import datetime
from BACAD_feature import APP_FEATURES
from DetectionModel import RandomForest, SVDModel
from Dynamtic_Feature_Extraction import FeatureExtractor

# ==== 参数设置 ====
APISetIndices = range(1, 9)  # APISetIndex 1 到 8
test_types = ['Malicious', 'Exploited']  # 测试类型
model_names = ['RandomForest', 'SVM']  # 使用的检测模型列表

# ==== 模型选择 ====
DETECTION_MODELS = {
    'RandomForest': RandomForest(),
    'SVM': SVDModel()
}

# ==== 路径设置 ====
base_dir = os.path.dirname(os.path.abspath(__file__))

# ==== 获取当前时间戳 ====
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")

# ==== 遍历所有模型和组合进行测试 ====
for model_name in model_names:
    # 为每个模型创建一个文件夹
    model_dir = os.path.join(base_dir, 'result', model_name)
    os.makedirs(model_dir, exist_ok=True)

    # 遍历 APISetIndex 和 test_type 的组合
    for APISetIndex in APISetIndices:
        for test_type in test_types:
            app = 'humhub' if APISetIndex < 6 else 'memos'
            test_path = os.path.join(base_dir, 'test_data', f'APISet{APISetIndex}', f'{test_type}.csv')
            train_path = os.path.join(base_dir, 'train_data', app, f'{app}.csv')

            # 输出报告路径
            report_filename = os.path.join(model_dir,
                                           f"APISet{APISetIndex}_{test_type}_{model_name}_{timestamp}.txt")

            # ==== 提取特征 ====
            print(f"[INFO] 正在提取训练与测试特征：{train_path} / {test_path}")
            train_extractor = FeatureExtractor(train_path, features=APP_FEATURES)
            test_extractor = FeatureExtractor(test_path, features=APP_FEATURES)
            train_features_df, train_labels = train_extractor.get_features()
            test_features_df, test_labels = test_extractor.get_features()

            # ==== 对齐特征 ====
            test_columns = test_features_df.columns
            train_features_df = train_features_df.reindex(columns=test_columns, fill_value=0)
            test_features_df = test_features_df.reindex(columns=test_columns, fill_value=0)

            # ==== 模型训练与评估 ====
            model = DETECTION_MODELS[model_name]
            print(f"[INFO] 正在使用模型 {model_name} 进行训练与测试...")

            result = model.train_and_save_model_from_data(train_features_df, train_labels,
                                                          test_features_df, test_labels)
            print(result)

            # ==== 写入报告 ====
            os.makedirs(os.path.dirname(report_filename), exist_ok=True)
            with open(report_filename, 'w', encoding='utf-8') as f:
                f.write(f"BACAD{model_name} 测试结果\n")
                f.write(str(result))

            print(f"[INFO] 测试完成！报告已保存到：{report_filename}")
