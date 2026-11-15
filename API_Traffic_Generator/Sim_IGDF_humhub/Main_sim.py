# traffic_data_generation.py
import os
from os.path import dirname, exists
import json
import random
import pandas as pd
import numpy as np
from collections import defaultdict

from config.basic import *           # CURR_APP_NAME, LLM_MODEL_NAME
from config.log import LOGGER
from RAG_Agent.brain.Thoughts.LLM import QwenClient, DeepSeekClient


# ============ IGDF 超参数 ============
IGDF_EXPERT_CSV = f"{CURR_APP_NAME}_expert.csv"
IGDF_ITER = 2
IGDF_BATCH_PER_ITER = 200
IGDF_TOPK_RATIO = 0.5
TEXT_COLS = ["http_method","url","api_endpoint","header","data"]
SEED = 42

# ============ 路径 ============
def _paths():
    base_dir = dirname(__file__)
    json_path  = f"{base_dir}/serialized_llm_agents/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_IGDF'}.json"
    csv_path   = f"{base_dir}/simulated_traffic_data/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_IGDF'}.csv"
    final_path = f"{base_dir}/simulated_traffic_data/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_IGDF'}_final.csv"
    return base_dir, json_path, csv_path, final_path


# ============ 加载专家样本 ============
def _load_expert_dataset(base_dir:str) -> pd.DataFrame:
    p1 = os.path.join(base_dir, IGDF_EXPERT_CSV)
    p2 = os.path.abspath(os.path.join(base_dir, "..", IGDF_EXPERT_CSV))
    f = p1 if os.path.exists(p1) else p2
    if not os.path.exists(f):
        raise FileNotFoundError(f"未找到专家样本：{p1} 或 {p2}")
    df = pd.read_csv(f)
    if "user_type" in df.columns:
        df = df[df["user_type"].astype(str).str.strip().isin(["0","normal","Normal","NORMAL"])]
    df = df.reset_index(drop=True)
    LOGGER.info(f"[IGDF] 载入专家样本 {len(df)} 条。")
    return df


# ============ Prompt 构造 ============
def _row_to_jsonlike(r: pd.Series) -> dict:
    out = {
        "http_method": str(r.get("http_method","")).upper(),
        "url": str(r.get("url","")),
        "api_endpoint": str(r.get("api_endpoint","")),
        "header": str(r.get("header","")),
        "data": str(r.get("data","")),
        "originial_status": int(r.get("originial_status", 200)) if str(r.get("originial_status","")).isdigit() else 200,
        "revised_status": int(r.get("revised_status", 200)) if str(r.get("revised_status","")).isdigit() else 200,
        "execution_time": float(r.get("execution_time", 0.1)) if str(r.get("execution_time","")) != "" else 0.1,
        "data_valid": True,
        "seq_valid": True,
        "user_type": 0,
        "data_type": 0
    }
    return out

def _build_prompt(expert_df: pd.DataFrame, synth_df: pd.DataFrame | None, k_expert=3, k_synth=1) -> str:
    eg = []
    for r in expert_df.sample(min(k_expert, len(expert_df)), random_state=random.randint(0, 10_000)).itertuples(index=False):
        eg.append(_row_to_jsonlike(pd.Series(r._asdict()) if hasattr(r, "_asdict") else pd.Series(r._asdict())))
    if synth_df is not None and len(synth_df) > 0 and k_synth > 0:
        for r in synth_df.sample(min(k_synth, len(synth_df)), random_state=random.randint(0, 10_000)).itertuples(index=False):
            eg.append(_row_to_jsonlike(pd.Series(r._asdict())))
    prompt = (
        "Below are API request samples (JSON). Please generate NEW samples with the SAME FORMAT but DIFFERENT CONTENT.\n"
        "Return ONLY valid JSON array; do NOT include explanation.\n\n"
        + json.dumps(eg, ensure_ascii=False, indent=2)
        + "\n\nNow output JSON array of new samples (length = N)."
    )
    return prompt


# ============ LLM 生成 ============
def _llm_generate_samples(n_target:int, expert_df:pd.DataFrame, synth_df:pd.DataFrame|None) -> list[dict]:
    import json, random, time
    client = DeepSeekClient()

    def _extract_json_objects_stream(s: str) -> list[dict]:
        if not s:
            return []
        objs = []
        start = s.find("[")
        if start == -1:
            start = s.find("{")
            if start == -1:
                return []
        depth = 0
        obj_start = None
        in_str = False
        escape = False
        for i, ch in enumerate(s[start:], start):
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    if depth == 0:
                        obj_start = i
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and obj_start is not None:
                        try:
                            js = json.loads(s[obj_start:i+1])
                            if isinstance(js, dict):
                                objs.append(js)
                        except Exception:
                            pass
                        obj_start = None
        return objs

    out = []
    for i in range(n_target):
        n_per_user = random.randint(15, 20)
        prompt = _build_prompt(expert_df, synth_df, k_expert=3, k_synth=1)
        prompt += (
            f"\n请基于以上示例，模拟一个新用户的完整访问过程，"
            f"生成约 {n_per_user} 条 API 请求，"
            "要求字段名与示例完全一致，"
            "严格输出 JSON 数组，不得包含任何说明或注释。"
        )
        try:
            txt = client.Think([
                {"role": "system", "content": "你是一个高保真数据生成器，只能输出JSON数组，不得添加文字。"},
                {"role": "user", "content": prompt}
            ])
            objs = _extract_json_objects_stream(str(txt))
            if len(objs) < 10:
                txt2 = client.Think([
                    {"role": "system", "content": "只输出JSON数组，不得添加任何说明。"},
                    {"role": "user", "content": prompt}
                ])
                objs.extend(_extract_json_objects_stream(str(txt2)))
            for o in objs:
                o["user_index"] = i
            out.extend(objs)
            LOGGER.info(f"[IGDF][LLM] ✅ 用户 {i} 生成 {len(objs)} 条请求。")
        except Exception as e:
            LOGGER.warning(f"[IGDF][LLM] ❌ 第 {i+1} 用户出错: {e}")
        time.sleep(1)
    return out


# ============ 轻量 VAE & 过滤（略同原） ============
def _build_vocab(rows: list[dict]) -> dict:
    vocab = {}
    def add_token(tok):
        if tok not in vocab:
            vocab[tok] = len(vocab)+1
    for r in rows:
        for c in TEXT_COLS:
            for tok in str(r.get(c,"")).split():
                add_token(tok[:32])
    return vocab

def _encode_bow(row: dict, vocab: dict) -> np.ndarray:
    v = np.zeros(len(vocab), dtype=np.float32)
    for c in TEXT_COLS:
        for tok in str(row.get(c,"")).split():
            idx = vocab.get(tok[:32])
            if idx: v[idx-1] += 1.0
    if v.sum()>0: v = v / np.linalg.norm(v)
    return v

class TinyVAE:
    def __init__(self, latent_dim=16):
        self.latent_dim = latent_dim
        self.mean = None
        self.U = None
    def fit(self, X: np.ndarray):
        X = X - X.mean(0, keepdims=True)
        U, S, VT = np.linalg.svd(X, full_matrices=False)
        k = min(self.latent_dim, VT.shape[0])
        self.U = VT[:k]
        self.mean = X.mean(0)
        return self
    def recon_error(self, x: np.ndarray) -> float:
        if self.U is None:
            return float(np.linalg.norm(x))
        x0 = x - self.mean
        z  = self.U @ x0
        xr = (self.U.T @ z) + self.mean
        return float(np.linalg.norm(x0 - xr))

def _dual_channel_filter(expert_rows, pseudo_rows, prev_synth_rows=None, topk_ratio=0.5):
    vocab = _build_vocab(expert_rows + pseudo_rows + (prev_synth_rows or []))
    E = np.stack([_encode_bow(r, vocab) for r in expert_rows]) if expert_rows else np.zeros((0, len(vocab)), np.float32)
    P = np.stack([_encode_bow(r, vocab) for r in pseudo_rows]) if pseudo_rows else np.zeros((0, len(vocab)), np.float32)
    S = np.stack([_encode_bow(r, vocab) for r in (prev_synth_rows or [])]) if (prev_synth_rows) else np.zeros((0, len(vocab)), np.float32)
    ev = TinyVAE(latent_dim=min(16, max(4, E.shape[1]//8 or 4)))
    if len(E) >= 4: ev.fit(E)
    e_err = np.array([ev.recon_error(x) for x in P]) if len(P) else np.array([])
    base_for_pseudo = S if len(S)>0 else E
    pv = TinyVAE(latent_dim=min(16, max(4, base_for_pseudo.shape[1]//8 or 4)))
    if len(base_for_pseudo) >= 4: pv.fit(base_for_pseudo)
    p_err = np.array([pv.recon_error(x) for x in P]) if len(P) else np.array([])
    ref = base_for_pseudo.mean(0) if len(base_for_pseudo)>0 else np.zeros((len(vocab),), np.float32)
    infl = np.array([float(np.linalg.norm(x - ref)) for x in P]) if len(P) else np.array([])
    if len(P)==0: return []
    score = 0.5*e_err + 0.3*p_err + 0.2*infl
    k = max(1, int(len(P) * topk_ratio))
    idx = np.argsort(score)[:k]
    return [pseudo_rows[i] for i in idx.tolist()]


# ============ IGDF 主流程（实时写入 + 断点续写） ============
def _igdf_iterate(expert_df: pd.DataFrame, target_total: int, csv_path: str) -> pd.DataFrame:
    random.seed(SEED); np.random.seed(SEED)
    expert_rows = [_row_to_jsonlike(r) for _, r in expert_df.iterrows()]
    synth_rows: list[dict] = []

    done_users = 0
    if os.path.exists(csv_path):
        try:
            df_exist = pd.read_csv(csv_path)
            done_users = int(df_exist["user_index"].max()) + 1 if len(df_exist) > 0 else 0
            LOGGER.info(f"[IGDF] 检测到已有进度：已生成 {done_users} 个用户。")
        except Exception:
            done_users = 0

    cur_total = 0
    for it in range(IGDF_ITER):
        need = min(IGDF_BATCH_PER_ITER, target_total - cur_total)
        if need <= 0:
            break
        LOGGER.info(f"[IGDF] Iter {it+1}/{IGDF_ITER}: LLM 生成 {need} 个用户样本...")

        for i in range(need):
            user_index = done_users + i
            pseudo_rows = _llm_generate_samples(1, expert_df=expert_df, synth_df=pd.DataFrame(synth_rows) if synth_rows else None)
            kept = _dual_channel_filter(expert_rows, pseudo_rows, synth_rows if len(synth_rows)>0 else None, topk_ratio=IGDF_TOPK_RATIO)
            synth_rows.extend(kept)

            df_part = pd.DataFrame([{
                "user_index":  user_index,
                "username":    f"igdf_user_{user_index}",
                "http_method": o.get("http_method", "GET"),
                "url":         o.get("url",""),
                "api_endpoint":o.get("api_endpoint",""),
                "header":      o.get("header",""),
                "data":        o.get("data",""),
                "originial_status":  o.get("originial_status", 200),
                "revised_status":    o.get("revised_status", 200),
                "execution_time":    o.get("execution_time", 0.1),
                "user_type":         0,
                "data_type":         0,
                "data_valid":        True,
                "seq_valid":         True
            } for o in kept])
            header = not os.path.exists(csv_path)
            df_part.to_csv(csv_path, mode="a", index=False, header=header)
            LOGGER.info(f"[IGDF] ✅ 写入 user_index={user_index} 的 {len(kept)} 条样本。")

        cur_total += len(synth_rows)
        if cur_total >= target_total:
            break
    return pd.DataFrame(synth_rows)


# ============ 三阶段 API ============
def generate_agents_json(force: bool = False) -> str:
    base_dir, json_path, _, _ = _paths()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    if exists(json_path) and not force:
        return json_path
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"igdf": True}, f, ensure_ascii=False, indent=2)
    return json_path

def build_traffic_csv_from_json(force: bool = False) -> str:
    base_dir, json_path, csv_path, _ = _paths()
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    expert_df = _load_expert_dataset(base_dir)
    target_total = IGDF_BATCH_PER_ITER * IGDF_ITER
    synth_df = _igdf_iterate(expert_df, target_total=target_total, csv_path=csv_path)
    LOGGER.info(f"[DONE] IGDF 合成 CSV 已生成：{csv_path}（{len(synth_df)} 条）")
    return csv_path

def filter_data_sequences_from_csv(ratio: float = 0.5, force: bool = False) -> str:
    base_dir, _, csv_path, final_path = _paths()
    os.makedirs(os.path.dirname(final_path), exist_ok=True)
    if not exists(csv_path):
        raise FileNotFoundError(f"未找到 IGDF CSV：{csv_path}")
    df = pd.read_csv(csv_path)
    if ratio >= 1.0:
        df.to_csv(final_path, index=False)
        return final_path
    k = max(1, int(len(df)*ratio))
    df.sample(k, random_state=SEED).to_csv(final_path, index=False)
    return final_path


# ============ 主入口 ============
if __name__ == '__main__':
    LOGGER.info(f"启动 {CURR_APP_NAME} 流量数据生成流程（IGDF 实时写入版）...")
    json_path  = generate_agents_json(force=False)
    csv_path   = build_traffic_csv_from_json(force=False)
    final_path = filter_data_sequences_from_csv(ratio=1.0, force=False)
    LOGGER.info(f"[ALL DONE]\nJSON: {json_path}\nCSV: {csv_path}\nFINAL: {final_path}")
