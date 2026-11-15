import json

import pandas as pd
import numpy as np
from urllib.parse import urlparse, parse_qs
from collections import Counter
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import Complete_feature as feature  # 你自定义的 feature 类集合
from dateutil.tz import gettz




class FeatureExtractor:
    def __init__(self, file_path, features=None):
        """
        初始化 FeatureExtractor，读取数据文件并处理
        """
        self.file_path = file_path
        self.features = features if features else feature.APP_FEATURES
        self.df = self.load_data()
        self.user_data, self.user_labels = self.process_data()

    def load_data(self):
        """
        读取数据文件
        """
        df = pd.read_csv(self.file_path)


        # ✅ 新增字段支持（你要提取的字段）
        expected_columns = {
            'user_index', 'url', 'timestamp', 'http_method', 'request_body_size',
            'response_body_size', 'original_status', 'revised_status', 'execution_time',
            'api_endpoint', 'header', 'data', 'user_type', 'data_valid'
        }

        # 仅保留存在的字段
        available_columns = set(df.columns)
        relevant_columns = list(expected_columns & available_columns)
        df = df[relevant_columns]

        if 'timestamp' in df.columns:
            df['timestamp'] = df['timestamp'].str.strip()
            def revise_timestamp(timestamp):
                if not timestamp.endswith('+08:00'):
                    return timestamp + '+08:00'
                else:
                    return timestamp
            df['timestamp'] = df['timestamp'].apply(revise_timestamp)
            tz = gettz('Asia/Shanghai')
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True).dt.tz_convert(tz)
            df['timestamp'] = df['timestamp'].view('int64') // 10 ** 9

        print(len(df.groupby('user_index')))
        # 解析 header 列（如果是字符串）
        if 'header' in df.columns:
            def parse_header(val):
                if pd.isna(val):
                    return {}
                try:
                    return eval(val) if isinstance(val, str) else val
                except:
                    return {}
            df['header'] = df['header'].apply(parse_header)

        # 解析 data 列（如果是字符串）
        if 'data' in df.columns:
            def parse_data(val):
                if pd.isna(val):
                    return {}
                try:
                    return json.loads(val) if isinstance(val, str) else val
                except:
                    return {}
            df['data'] = df['data'].apply(parse_data)

        return df

    def process_data(self):
        """
        按 `user_index` 分组，并提取特征
        """
        user_groups = self.df.groupby('user_index')
        user_data_list, user_labels = [], []

        for user_index, group in user_groups:
            user_records = group.to_dict(orient='records')
            user_data_list.append(user_records)
            user_labels.append(group['user_type'].iloc[0])  # 获取用户类型（标签）

        return user_data_list, user_labels

    def extract_features(self, data):
        """
        对单个用户的数据提取所有特征
        """
        res = {}
        for f in self.features:
            try:
                val = f.get_val(data)
            except Exception as e:
                val = None
                print(f"[Warning] 特征 {f.signature} 计算失败: {e}")
            res[f.signature] = val
        
        return res

    def get_features(self):
        """
        提取所有用户的特征，并转换为 DataFrame
        """
        features = [self.extract_features(data) for data in self.user_data]
        features_df = pd.DataFrame(features)

        # 删除全为空的列
        # features_df = features_df.dropna(axis=1, how='all')

        # 填补部分缺失值（可选）
        features_df = features_df.fillna(0)
        

        return features_df, self.user_labels

# # ✅ 替换为你的实际文件路径
# file_path = "./Test/Set2/Exploited.csv"

# # ✅ 实例化特征提取器
# extractor = FeatureExtractor(file_path=file_path, features=feature.APP_FEATURES)

# # ✅ 提取特征和标签
# X, y = extractor.get_features()

# # ✅ 打印结果
# print("📊 特征维度 (样本数, 特征数):", X.shape)
# print("🎯 标签样本数:", len(y))
# print("🎯 标签示例:", y[:5])
# print("\n📌 前5个特征行示例:\n", X.head())


