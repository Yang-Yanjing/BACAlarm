import datetime

import pandas as pd

from Complete_feature import APP_FEATURES
from DetectionModel import AECNN, AEMLP, GANomaly, RandomForest, VAECNN, XGBoost, AdaptiveVotingModel
from Dynamtic_Feature_Extraction import FeatureExtractor

DETECTION_MODELS = {
    'AE_CNN': AECNN(),
    'AE_MLP': AEMLP(),
    'GANomaly': GANomaly(),
    'RandomForest': RandomForest(),
    'VAE_CNN': VAECNN(),
    'XGBoost': XGBoost(),
    'AdaptiveVoting': AdaptiveVotingModel(),
}

import os

LLMs = ['qwen', 'deepseek', 'gpt', 'llama', 'o1']
# for APISetIndex in [1,2,3,4,5,6,7,10]:
for APISetIndex in [6,7,10]:
    for test_type in ['Malicious', 'Exploited']:
        test_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'test_data',
                                 f'APISet{APISetIndex}', f'{test_type}.csv')

        # +++++++++++++++++++++++++++++++++++++++++++++++测试利用仿真数据集训练的模型+++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")
        report_filename = f"APISet{APISetIndex}_{test_type}Test_for_simudata_model_with_RBAC&ABAC_{timestamp}.txt"
        app = 'humhub' if APISetIndex < 6 else 'memos'
        for LLM in LLMs:
            train_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'simu_traffic_data',
                                      app, f'{LLM}.csv')
            # ✅ 提取特征
            train_extractor = FeatureExtractor(train_path, features=APP_FEATURES)
            test_extractor = FeatureExtractor(test_path, features=APP_FEATURES)
            train_features_df, train_labels = train_extractor.get_features()
            test_features_df, test_labels = test_extractor.get_features()
            exploiteds = test_extractor.exploiteds

            # ✅ 统一对齐
            test_columns = test_features_df.columns
            train_features_df = train_features_df.reindex(columns=test_columns, fill_value=0)
            test_features_df = test_features_df.reindex(columns=test_columns, fill_value=0)
            # ✅ 传入模型（你需要让模型支持传 DataFrame）
            for name, model in DETECTION_MODELS.items():
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'simudata_model_with_RBAC&ABAC_reports',
                                       report_filename), 'a', encoding='utf-8') as file:
                    file.write(f'\n\n\n {LLM} {name}\n')
                    file.write(str(model.train_and_save_model_from_data(
                        train_features_df, train_labels,
                        test_features_df, test_labels, exploiteds=exploiteds
                    )))

