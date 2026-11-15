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
# import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

import BACAD_feature as feature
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

from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os


class SVDModel(DetectionModel):
    @staticmethod
    def override(func):
        return func

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        # 拆分训练集 & 验证集
        train_features_df, val_features_df, train_labels, val_labels = train_test_split(
            train_features_df, train_labels, test_size=0.2, random_state=42
        )

        print("最终选择的特征:")
        print(list(train_features_df.columns))
        print(f"最终特征数量: {len(train_features_df.columns)}")

        # 确保列一致
        val_features_df = val_features_df[train_features_df.columns]
        test_features_df = test_features_df[train_features_df.columns]

        # 标准化特征
        scaler = StandardScaler()
        train_features_scaled = scaler.fit_transform(train_features_df)
        val_features_scaled = scaler.transform(val_features_df)
        test_features_scaled = scaler.transform(test_features_df)

        # 标签编码
        label_encoder = LabelEncoder()
        train_labels_encoded = label_encoder.fit_transform(train_labels)
        val_labels_encoded = label_encoder.transform(val_labels)
        test_labels_encoded = label_encoder.transform(test_labels)

        # ✅ SVD + LogisticRegression 管道
        svd = TruncatedSVD(n_components=min(100, train_features_scaled.shape[1]-1), random_state=42)
        clf = LogisticRegression(max_iter=500, random_state=42)
        svd_pipeline = Pipeline([
            ('svd', svd),
            ('clf', clf)
        ])

        # 训练模型
        svd_pipeline.fit(train_features_scaled, train_labels_encoded)

        # 评估
        test_preds = svd_pipeline.predict(test_features_scaled)
        print(f"\nSVDModel 测试集准确率: {accuracy_score(test_labels_encoded, test_preds):.4f}")
        print("SVDModel 分类报告:")
        report = classification_report(test_labels_encoded, test_preds)

        # ✅ 保存模型、缩放器、编码器、特征名
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'SVD')
        os.makedirs(base_dir, exist_ok=True)

        joblib.dump(svd_pipeline, os.path.join(base_dir, 'svd_model.pkl'))
        joblib.dump(scaler, os.path.join(base_dir, 'scaler.pkl'))
        joblib.dump(label_encoder, os.path.join(base_dir, 'label_encoder.pkl'))
        joblib.dump(list(train_features_df.columns), os.path.join(base_dir, 'feature_names.pkl'))

        return report

    @override
    def predict(self, data):
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'SVD')
        svd_pipeline = joblib.load(os.path.join(base_dir, 'svd_model.pkl'))
        scaler = joblib.load(os.path.join(base_dir, 'scaler.pkl'))
        label_encoder = joblib.load(os.path.join(base_dir, 'label_encoder.pkl'))
        feature_names = joblib.load(os.path.join(base_dir, 'feature_names.pkl'))

        new_data = data[feature_names]
        new_data_scaled = scaler.transform(new_data)
        preds = svd_pipeline.predict(new_data_scaled)
        pred_labels = label_encoder.inverse_transform(preds)

        if hasattr(svd_pipeline, 'predict_proba'):
            pred_proba = svd_pipeline.predict_proba(new_data_scaled)
            confidences = pred_proba[np.arange(len(preds)), preds]
        else:
            confidences = np.ones(len(preds))

        return pred_labels, confidences




