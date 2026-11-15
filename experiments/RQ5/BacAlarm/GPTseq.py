import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import joblib

# =============================
# GPT风格序列预测模型
# =============================

class SequencePredictor(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=512,
            dropout=dropout,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        emb = self.embedding(x)
        out = self.transformer(emb)
        logits = self.fc_out(out)
        return logits, out


# =============================
# 数据编码工具
# =============================

def build_vocab(sequences):
    vocab = set()
    for seq in sequences:
        vocab.update(seq)
    token2idx = {token: i + 1 for i, token in enumerate(sorted(vocab))}
    token2idx["[PAD]"] = 0
    idx2token = {i: t for t, i in token2idx.items()}
    return token2idx, idx2token


def encode_sequence(seq, token2idx, max_len):
    ids = [token2idx.get(tok, 0) for tok in seq]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids


def make_batches(inputs, targets, batch_size=32):
    for i in range(0, len(inputs), batch_size):
        yield (
            torch.tensor(inputs[i:i + batch_size], dtype=torch.long),
            torch.tensor(targets[i:i + batch_size], dtype=torch.long)
        )


# =============================
# 离线训练（仅正常流量）
# =============================

def train_sequence_model(base_dir, proj, simulation, embed_dim=128, n_heads=4, n_layers=2, epochs=10, max_seq_len=50):
    """仅用正常流量（label==0）训练序列预测模型"""
    train_path = os.path.join(base_dir, 'train_data', f'{proj}', f'{simulation}.csv')
    print(f"📂 加载训练数据: {train_path}")

    df = pd.read_csv(train_path)
    required_cols = {'user_index', 'url', 'http_method', 'revised_status', 'user_type'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"数据缺少列: {required_cols}")

    df = df[df["user_type"] == 0]
    print(f"✅ 使用正常样本 {len(df)} 条")

    # 构建每个用户的访问序列
    sequences = []
    for _, group in df.groupby('user_index'):
        seq = [f"{r['http_method']}_{r['revised_status']}_{r['url']}" for _, r in group.iterrows()]
        if len(seq) >= 2:
            sequences.append(seq)

    print(f"共 {len(sequences)} 条用户访问序列")
    token2idx, idx2token = build_vocab(sequences)
    vocab_size = len(token2idx)

    encoded_sequences = [encode_sequence(seq, token2idx, max_seq_len) for seq in sequences]
    inputs = [seq[:-1] for seq in encoded_sequences]
    targets = [seq[1:] for seq in encoded_sequences]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SequencePredictor(vocab_size, embed_dim, n_heads, n_layers).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in make_batches(inputs, targets, batch_size=32):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits, _ = model(batch_x)
            loss = criterion(logits.transpose(1, 2), batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{epochs} | Loss: {total_loss / len(inputs):.6f}")

    # 保存模型
    model_dir = os.path.join(base_dir, "models", "SequencePredictor", proj)
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(model_dir, "seq_predictor.pth"))
    joblib.dump(token2idx, os.path.join(model_dir, "token2idx.pkl"))
    print(f"✅ 模型保存至: {model_dir}")

    return model, token2idx


# =============================
# 异常分数计算（预测偏差）
# =============================

@torch.no_grad()
def compute_sequence_anomaly_score(seq, base_dir, project, embed_dim=128, n_heads=4, n_layers=2, max_seq_len=50):
    """给单个序列计算加权异常分数"""
    model_dir = os.path.join(base_dir, "models", "SequencePredictor", project)
    token2idx = joblib.load(os.path.join(model_dir, "token2idx.pkl"))
    vocab_size = len(token2idx)

    model = SequencePredictor(vocab_size, embed_dim, n_heads, n_layers)
    model.load_state_dict(torch.load(os.path.join(model_dir, "seq_predictor.pth"), map_location="cpu"))
    model.eval()

    ids = [token2idx.get(tok, 0) for tok in seq if tok in token2idx]
    if len(ids) < 2:
        return 0.0

    total_score, weight_sum = 0.0, 0.0
    for i in range(1, len(ids)):
        prev = torch.tensor(ids[:i], dtype=torch.long).unsqueeze(0)
        logits, _ = model(prev)
        probs = torch.softmax(logits[0, -1], dim=-1)
        target = ids[i]
        target_prob = probs[target].item() if target < len(probs) else 1e-8
        anomaly = -np.log(target_prob + 1e-8)
        weight = np.exp(i / len(ids))  # 越靠后权重越大
        total_score += anomaly * weight
        weight_sum += weight

    return total_score / weight_sum


def compute_anomaly_feature_for_dataset(df, base_dir, project):
    """计算整个数据集的序列异常特征（每个 user_index 一个累计分数）"""
    user_scores = []
    for uid, group in df.groupby("user_index"):
        seq = [f"{r['http_method']}_{r['revised_status']}_{r['url']}" for _, r in group.iterrows()]
        score = compute_sequence_anomaly_score(seq, base_dir, project)
        user_scores.append((uid, score))
    return pd.DataFrame(user_scores, columns=["user_index", "seq_anomaly_score"])

if __name__ == "__main__":
    import os
    import pandas as pd
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    from GPTseq import compute_sequence_anomaly_score

    # ==== 配置 ====
    proj = "memos"
    simulation = "BACAlarm"
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ==== 加载数据 ====
    csv_path = os.path.join(base_dir, 'Sim_Train', proj, f"{simulation}.csv")
    print(f"[INFO] 加载数据: {csv_path}")
    df = pd.read_csv(csv_path)

    if "user_index" not in df.columns or "user_type" not in df.columns:
        raise ValueError("数据中必须包含 'user_index' 和 'user_type' 列。")

    # ==== 聚合每个用户的访问序列 ====
    print(f"[INFO] 按 user_index 聚合序列...")
    user_seqs, user_types = [], []
    for uid, group in df.groupby("user_index"):
        seq = [f"{r['http_method']}_{r['revised_status']}_{r['url']}" for _, r in group.iterrows()]
        if len(seq) < 2:
            continue
        user_seqs.append(seq)
        user_types.append(group["user_type"].iloc[0])  # 每个用户一个类型

    print(f"[INFO] 共聚合用户数: {len(user_seqs)}")

    # ==== 计算每个用户的序列异常得分 ====
    print(f"[INFO] 开始计算用户级序列异常分数...")
    scores = []
    for seq in user_seqs:
        score = compute_sequence_anomaly_score(seq, base_dir, project=proj)
        scores.append(score)
    scores = np.array(scores)

    # ==== 阈值划分（Top 10% 预测为异常） ====
    threshold = np.percentile(scores, 30)
    pred_labels = (scores >= threshold).astype(int)

    df_eval = pd.DataFrame({
        "seq_anomaly_score": scores,
        "label_true": user_types,
        "label_pred": pred_labels
    })

    # ==== 评估结果 ====
    print("\n===== 分类报告 (Top 10% 预测为异常) =====")
    print(classification_report(df_eval["label_true"], df_eval["label_pred"], digits=4))

    print("\n===== 混淆矩阵 =====")
    print(confusion_matrix(df_eval["label_true"], df_eval["label_pred"]))