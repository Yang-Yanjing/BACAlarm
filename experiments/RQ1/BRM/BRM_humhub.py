import numpy as np
import pandas as pd
from urllib.parse import urlparse, parse_qs
import json
import ast
import joblib
import re
from sklearn.metrics import classification_report
from sklearn.preprocessing import MinMaxScaler
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm  # 加在文件开头
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef


BASE_DIR = Path(__file__).resolve().parent

# Model artifacts are resolved relative to this experiment directory.
scaler_path = BASE_DIR / 'output' / 'humhub' / 'risk_scaler.pkl'
risk_threshold_path = BASE_DIR / 'output' / 'humhub' / 'risk_threshold.json'



# 加载语义模型
bert_model = SentenceTransformer(os.getenv('BRM_SENTENCE_MODEL', 'sentence-transformers/all-MiniLM-L6-v2'))

def extract_features_from_row(row):
    url = row['url']
    data = row['data'] if pd.notnull(row['data']) else ""
    header_str = row['header'] if pd.notnull(row['header']) else "{}"

    try:
        headers = ast.literal_eval(header_str)
    except Exception:
        headers = {}

    parsed_url = urlparse(url)
    query_params = parse_qs(parsed_url.query)
    cookie_flag = 1 if 'cookie' in {k.lower() for k in headers.keys()} else 0
    content_length = int(headers.get('Content-Length', len(data)))
    accept_encoding_len = len(headers.get('Accept-Encoding', ''))
    param_key_length = sum(len(k) for k in query_params.keys())
    data_field_count = len(data.split('=')) if '=' in data else 0

    uuid_in_url = int(bool(re.search(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-', url)))
    admin_in_data = int('admin' in data.lower())
    token_like = int(bool(re.search(r'[a-f0-9]{32,}', str(headers.values()))))

    # 拼接语义输入文本
    semantic_text = f"{row['method']} {url} | {header_str} | {data}"
    semantic_vector = bert_model.encode(semantic_text)

    base_features = pd.Series({
        'url_path_len': len([seg for seg in parsed_url.path.split('/') if seg]),
        'query_param_count': len(query_params),
        'param_key_len': param_key_length,
        'data_length': len(str(data)),
        'data_field_count': data_field_count,
        'has_cookie': cookie_flag,
        'content_length': content_length,
        'accept_encoding_len': accept_encoding_len,
        'method_is_post': 1 if str(row['method']).upper() == 'POST' else 0,
        'uuid_in_url': uuid_in_url,
        'admin_in_data': admin_in_data,
        'token_like_header': token_like
    })

    # 合并结构特征和语义特征
    all_features = pd.concat([base_features, pd.Series(semantic_vector, index=[f'sem_{i}' for i in range(len(semantic_vector))])])
    return pd.DataFrame([all_features])

def build_riemannian_matrix(row):
    vec = np.array(row)
    dim = len(vec)
    G = np.zeros((dim, dim))
    for i in range(dim):
        G[i, i] = np.exp((vec[i] ** 2 + vec[i] ** 2) / 2)
    return G

def calculate_risk(row):
    G = build_riemannian_matrix(row)
    try:
        det = np.linalg.det(G)
        return np.sqrt(det) if det > 0 else 0
    except np.linalg.LinAlgError:
        return 0

def train_model():
    dfs = [pd.read_csv(path) for path in train_paths]
    train_df = pd.concat(dfs, ignore_index=True)
    train_df = train_df[train_df['type'] == 0]

    all_features = pd.concat([extract_features_from_row(row) for _, row in train_df.iterrows()], ignore_index=True)
    scaler = MinMaxScaler()
    scaler.fit(all_features)
    standardized = pd.DataFrame(scaler.transform(all_features), columns=all_features.columns)

    risks = [calculate_risk(row) for _, row in standardized.iterrows()]
    mean_risk = np.mean(risks)
    std_risk = np.std(risks)
    threshold = mean_risk + 2 * std_risk

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    with open(risk_threshold_path, 'w', encoding='utf-8') as f:
        json.dump({'mean': mean_risk, 'std': std_risk, 'threshold': threshold}, f, indent=4)
    print("Model trained and saved.")


def evaluate_by_user_group(test_path):
    scaler = joblib.load(scaler_path)
    with open(risk_threshold_path, 'r', encoding='utf-8') as f:
        threshold = json.load(f)['threshold']

    df = pd.read_csv(test_path)
    user_results = {}

    print("Evaluating user-level risks...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        user_idx = row['user_index']
        features = extract_features_from_row(row).iloc[0:1]
        standardized = pd.DataFrame(scaler.transform(features), columns=features.columns)
        risk = calculate_risk(standardized.iloc[0])

        # 只要有一个风险大于阈值，标记为异常
        if user_idx not in user_results:
            user_results[user_idx] = {
                'pred': 0,
                'true': int(row['user_type'])
            }
        if risk > threshold:
            user_results[user_idx]['pred'] = 1

    y_true = [entry['true'] for entry in user_results.values()]
    y_pred = [entry['pred'] for entry in user_results.values()]

    report = classification_report(y_true, y_pred, digits=4)
    print("User-level Threshold-based Risk Prediction Report:")
    print(report)

def evaluate_all_test_files(test_dir, output_path="evaluation_results.txt"):
    scaler = joblib.load(scaler_path)
    with open(risk_threshold_path, 'r', encoding='utf-8') as f:
        threshold = json.load(f)['threshold']

    results = []
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.csv')]

    with open(output_path, 'w', encoding='utf-8') as out_file:
        out_file.write("Evaluation Results (User-Level):\n\n")

        for file in test_files:
            file_path = os.path.join(test_dir, file)
            df = pd.read_csv(file_path)
            user_scores = {}

            print(f"Processing: {file} ({len(df)} rows)")
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  → {file}"):
                user_idx = row['user_index']
                features = extract_features_from_row(row).iloc[0:1]
                standardized = pd.DataFrame(scaler.transform(features), columns=features.columns)
                risk = calculate_risk(standardized.iloc[0])

                if user_idx not in user_scores:
                    user_scores[user_idx] = {
                        'risk': 0,
                        'true': int(row['user_type'])
                    }
                if risk > user_scores[user_idx]['risk']:
                    user_scores[user_idx]['risk'] = risk

            # Get ground truth
            y_true = [entry['true'] for entry in user_scores.values()]
            
            # --- 阈值方法 ---
            y_pred_threshold = [1 if entry['risk'] > threshold else 0 for entry in user_scores.values()]
            acc1 = accuracy_score(y_true, y_pred_threshold)
            p1 = precision_score(y_true, y_pred_threshold, zero_division=0)
            r1 = recall_score(y_true, y_pred_threshold, zero_division=0)
            f11 = f1_score(y_true, y_pred_threshold, zero_division=0)
            mcc1 = matthews_corrcoef(y_true, y_pred_threshold)

            # --- Top-50 方法 ---
            sorted_users = sorted(user_scores.items(), key=lambda x: x[1]['risk'], reverse=True)
            top_50_users = set([user[0] for user in sorted_users[:50]])
            y_pred_top50 = [1 if user in top_50_users else 0 for user in user_scores.keys()]
            acc2 = accuracy_score(y_true, y_pred_top50)
            p2 = precision_score(y_true, y_pred_top50, zero_division=0)
            r2 = recall_score(y_true, y_pred_top50, zero_division=0)
            f12 = f1_score(y_true, y_pred_top50, zero_division=0)
            mcc2 = matthews_corrcoef(y_true, y_pred_top50)

            # Save both sets of results
            results.append({
                'file': file,
                'threshold': {
                    'accuracy': acc1, 'precision': p1, 'recall': r1, 'f1_score': f11, 'mcc': mcc1
                },
                'top50': {
                    'accuracy': acc2, 'precision': p2, 'recall': r2, 'f1_score': f12, 'mcc': mcc2
                }
            })

            # Write to file
            out_file.write(f"File: {file}\n")
            out_file.write("  [Threshold-based]\n")
            out_file.write(f"    Accuracy:  {acc1:.4f}\n")
            out_file.write(f"    Precision: {p1:.4f}\n")
            out_file.write(f"    Recall:    {r1:.4f}\n")
            out_file.write(f"    F1 Score:  {f11:.4f}\n")
            out_file.write(f"    MCC:       {mcc1:.4f}\n")
            out_file.write("  [Top-50 based]\n")
            out_file.write(f"    Accuracy:  {acc2:.4f}\n")
            out_file.write(f"    Precision: {p2:.4f}\n")
            out_file.write(f"    Recall:    {r2:.4f}\n")
            out_file.write(f"    F1 Score:  {f12:.4f}\n")
            out_file.write(f"    MCC:       {mcc2:.4f}\n\n")

    print(f"\n✅ Evaluation results saved to {output_path}")


if __name__ == '__main__':
    train_paths = [
    str(BASE_DIR / 'data' / 'train' / 'humhub_train.csv'),
    str(BASE_DIR / 'data' / 'train' / 'humhub_val.csv')
]
    train_model()


    test_folder = BASE_DIR / 'data' / 'test2'
    evaluate_all_test_files(str(test_folder), output_path=str(BASE_DIR / "evaluation_results_humhub.txt"))
