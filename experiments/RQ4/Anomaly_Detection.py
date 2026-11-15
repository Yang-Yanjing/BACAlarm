import datetime
import os.path

import sklearn
from typing_extensions import override
from sklearn.preprocessing import  MinMaxScaler
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from tqdm import tqdm  # ✅ 进度条库

import joblib
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

import Complete_feature as feature
from Dynamtic_Feature_Extraction import FeatureExtractor


class DetectionModel:
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        return "Model Report"

    def predict(self, data):
        return []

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
    import sklearn.metrics
    return f"acc={acc} f1={f1} mcc={mcc} auc={auc} \n {sklearn.metrics.classification_report(test_labels, predictions,digits=4)}"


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

        # ✅ 添加这行以支持 SHAP 外部访问模型
        self.model = rf_model


        self.scaler = scaler
        self.test_features_scaled = test_features_scaled
        self.test_features = test_features_df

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

        
        # ✅ 添加这行以支持 SHAP 外部访问模型
        self.model = xgb_model
        self.scaler = scaler
        self.test_features_scaled = test_features_scaled
        self.test_features = test_features_df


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
