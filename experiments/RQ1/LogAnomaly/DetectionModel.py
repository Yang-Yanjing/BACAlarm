#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LogAnomaly DualLSTM (增强版) - 保留双塔结构，强化建模能力
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import joblib
from typing_extensions import override

# ===== 评估函数 =====
def classification_report(test_labels, predictions, pred_scores=None):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, precision_score, recall_score
    acc = accuracy_score(test_labels, predictions)
    f1 = f1_score(test_labels, predictions)
    mcc = matthews_corrcoef(test_labels, predictions)
    auc = roc_auc_score(test_labels, pred_scores if pred_scores is not None else predictions)
    precision = precision_score(test_labels, predictions)
    recall = recall_score(test_labels, predictions)
    return f"P={precision:.4f} R={recall:.4f} ACC={acc:.4f} F1={f1:.4f} MCC={mcc:.4f} AUC={auc:.4f} \n\n"

# ===== 接口基类 =====
class DetectionModel:
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        raise NotImplementedError()
    def predict(self, data):
        raise NotImplementedError()


# ===== DualLSTM 模型（增强） =====
class DualLSTM_Enhanced(nn.Module):
    def __init__(self, input_dim, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.seq_lstm = nn.LSTM(input_dim, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.cnt_lstm = nn.LSTM(input_dim, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden * 2)

        # 分别输出两个预测向量（可以是 template + count 特征）
        self.head_template = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, input_dim)
        )
        self.head_count = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, input_dim)
        )

    def forward(self, seq_emb, cnt_seq):
        _, (h1, _) = self.seq_lstm(seq_emb)  # (layers, B, H)
        _, (h2, _) = self.cnt_lstm(cnt_seq)
        h = torch.cat([h1[-1], h2[-1]], dim=-1)  # (B, 2H)
        h = self.norm(h)
        return self.head_template(h), self.head_count(h)  # 两个预测结果

# ===== LogAnomaly DualLSTM 增强实现 =====
class LogAnomaly_DualLSTM_Enhanced(DetectionModel):
    def __init__(self, window_size=5, epochs=25, lr=1e-3, dropout=0.2, hidden=128, alpha=0.7):
        """
        alpha: 联合损失的权重（cosine 部分）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.window_size = max(2, int(window_size))
        self.epochs = epochs
        self.lr = lr
        self.dropout = dropout
        self.hidden = hidden
        self.alpha = alpha

    def _build_sequences(self, X: np.ndarray):
        T = self.window_size
        if X.shape[0] <= T:
            return np.empty((0, T, X.shape[1]), dtype=np.float32), np.empty((0, X.shape[1]), dtype=np.float32)
        seqs, tgts = [], []
        for i in range(T, len(X)):
            seqs.append(X[i - T:i])
            tgts.append(X[i])
        return np.asarray(seqs, dtype=np.float32), np.asarray(tgts, dtype=np.float32)

    @override
    def train_and_save_model_from_data(self, train_features_df, train_labels, test_features_df, test_labels):
        X_train = np.nan_to_num(train_features_df.values)
        X_test = np.nan_to_num(test_features_df.values)
        y_train = np.asarray(train_labels)
        y_test = np.asarray(test_labels)

        # ===== 标准化 =====
        scaler = StandardScaler()
        X_all = scaler.fit_transform(np.vstack([X_train, X_test]))
        X_train = X_all[:len(X_train)]
        X_test = X_all[len(X_train):]


        normal_idx = np.where(y_train == 0)[0]
        X_train_norm = X_train[normal_idx]
        input_dim = X_train.shape[1]

        tr_seq, tr_tgt = self._build_sequences(X_train_norm)
        va_seq, va_tgt = self._build_sequences(X_test)
        y_va = y_test[self.window_size:]
        if tr_seq.shape[0] == 0 or va_seq.shape[0] == 0:
            return "P=0 R=0 ACC=0 F1=0 MCC=0 AUC=0 \n\n"

        tr_cnt, va_cnt = tr_seq.copy(), va_seq.copy()

        model = DualLSTM_Enhanced(input_dim=input_dim, hidden=self.hidden, dropout=self.dropout).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        mse = nn.MSELoss()

        tr_seq_t = torch.tensor(tr_seq, dtype=torch.float32).to(self.device)
        tr_cnt_t = torch.tensor(tr_cnt, dtype=torch.float32).to(self.device)
        tr_tgt_t = torch.tensor(tr_tgt, dtype=torch.float32).to(self.device)

        # ===== 训练 =====
        for ep in range(self.epochs):
            model.train()
            pred_temp, pred_cnt = model(tr_seq_t, tr_cnt_t)
            tgt = tr_tgt_t

            cos_loss = (1 - F.cosine_similarity(pred_temp, tgt, dim=-1)).mean()
            mse_loss = mse(pred_cnt, tgt)
            loss = self.alpha * cos_loss + (1 - self.alpha) * mse_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            print(f"[Train] Epoch {ep+1}/{self.epochs} loss={loss.item():.4f}")

        # ===== 阈值估计 =====
        with torch.no_grad():
            model.eval()
            p_temp, p_cnt = model(tr_seq_t, tr_cnt_t)
            cos_sim = F.cosine_similarity(p_temp, tr_tgt_t, dim=-1).cpu().numpy()
            recon_err = torch.mean((p_cnt - tr_tgt_t) ** 2, dim=-1).cpu().numpy()
            score_train = (1 - cos_sim) * 0.5 + recon_err * 0.5
        threshold = np.percentile(score_train, 95.0)

        # ===== 测试 =====
        va_seq_t = torch.tensor(va_seq, dtype=torch.float32).to(self.device)
        va_cnt_t = torch.tensor(va_cnt, dtype=torch.float32).to(self.device)
        va_tgt_t = torch.tensor(va_tgt, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            p_temp, p_cnt = model(va_seq_t, va_cnt_t)
            cos_sim = F.cosine_similarity(p_temp, va_tgt_t, dim=-1).cpu().numpy()
            recon_err = torch.mean((p_cnt - va_tgt_t) ** 2, dim=-1).cpu().numpy()
            score = (1 - cos_sim) * 0.5 + recon_err * 0.5

        preds = (score > threshold).astype(int)
        report = classification_report(y_va, preds, pred_scores=score)
        print(report)
        top_ratio = 0.1
        n_pos = int(len(score) * top_ratio)

        # 根据排序选择前30%的样本为正类（1）
        threshold_rank = np.sort(score)[-n_pos]  # 找到分数第70百分位的阈值
        preds = (score >= threshold_rank).astype(int)

        # 输出报告
        report = classification_report(y_va, preds)
        print(report)

        # ===== 保存 =====
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "LogAnomaly_Enhanced")
        os.makedirs(model_dir, exist_ok=True)
        torch.save({
            'state_dict': model.state_dict(),
            'input_dim': input_dim,
            'hidden': self.hidden,
            'dropout': self.dropout,
            'window_size': self.window_size,
            'threshold': threshold,
            'alpha': self.alpha
        }, os.path.join(model_dir, "dual_lstm_enh.pt"))
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))

        return report

    @override
    def predict(self, data):
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "LogAnomaly_Enhanced")
        ckpt = torch.load(os.path.join(model_dir, "dual_lstm_enh.pt"), map_location=self.device)
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

        X = np.nan_to_num(data.values if hasattr(data, "values") else data)
        X = scaler.transform(X)
        seq, tgt = self._build_sequences(X)
        if seq.shape[0] == 0:
            return np.zeros((0,), dtype=int)

        cnt = seq.copy()
        model = DualLSTM_Enhanced(input_dim=ckpt['input_dim'],
                                  hidden=ckpt['hidden'],
                                  dropout=ckpt['dropout']).to(self.device)
        model.load_state_dict(ckpt['state_dict'])
        model.eval()

        with torch.no_grad():
            seq_t = torch.tensor(seq, dtype=torch.float32).to(self.device)
            cnt_t = torch.tensor(cnt, dtype=torch.float32).to(self.device)
            tgt_t = torch.tensor(tgt, dtype=torch.float32).to(self.device)

            p_temp, p_cnt = model(seq_t, cnt_t)
            cos_sim = F.cosine_similarity(p_temp, tgt_t, dim=-1).cpu().numpy()
            recon_err = torch.mean((p_cnt - tgt_t) ** 2, dim=-1).cpu().numpy()
            score = (1 - cos_sim) * 0.5 + recon_err * 0.5

        preds = (score > ckpt['threshold']).astype(int)
        return preds
