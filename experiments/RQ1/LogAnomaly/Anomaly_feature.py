import numpy as np
import re
from urllib.parse import urlparse
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
import math
from gensim.models import Word2Vec
import pandas as pd

# ==============================
# 基类
# ==============================
class Feature:
    def __init__(self):
        self.signature = 'basic_feature'

    def get_val(self, data_seq):
        return 0.0


# ==============================
# FTTree 模板提取逻辑 (轻量版)
# ==============================
class FTTreeLite:
    VAR = "<*>"
    DIGIT_RE = re.compile(r"^\d+$")
    HEX_RE = re.compile(r"^(0x)?[0-9a-fA-F]+$")
    UUID_RE = re.compile(r"^[0-9a-fA-F-]{18,}$")

    @staticmethod
    def tokenize(msg):
        return re.findall(r"[A-Za-z0-9_/:\-]+", msg)

    @classmethod
    def is_variable(cls, tok):
        if cls.DIGIT_RE.match(tok): return True
        if cls.HEX_RE.match(tok): return True
        if cls.UUID_RE.match(tok): return True
        if len(tok) > 32: return True
        return False

    @classmethod
    def match_template(cls, msg):
        toks = cls.tokenize(msg)
        toks = [cls.VAR if cls.is_variable(t) else t for t in toks]
        return " ".join(toks) if toks else "<EMPTY>"


# ==============================
# 特征1：模板数量
# ==============================
class TemplateCountFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TemplateCountFeature'

    def get_val(self, data_seq):
        templates = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            templates.append(FTTreeLite.match_template(msg))
        return len(set(templates)) if templates else 0.0


# ==============================
# 特征2：模板重复率（重复模板比例）
# ==============================
class TemplateRepeatRatio(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TemplateRepeatRatio'

    def get_val(self, data_seq):
        templates = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            templates.append(FTTreeLite.match_template(msg))
        if not templates:
            return 0.0
        return 1 - len(set(templates)) / len(templates)


# ==============================
# 特征3：模板熵（序列多样性）
# ==============================
class TemplateEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TemplateEntropy'

    def get_val(self, data_seq):
        templates = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            templates.append(FTTreeLite.match_template(msg))
        if not templates:
            return 0.0
        counter = Counter(templates)
        total = sum(counter.values())
        probs = [v / total for v in counter.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)


# ==============================
# 特征4：模板切换率（前后模板是否变化）
# ==============================
class TemplateSwitchRate(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TemplateSwitchRate'

    def get_val(self, data_seq):
        seq = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            seq.append(FTTreeLite.match_template(msg))
        if len(seq) < 2:
            return 0.0
        switches = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i-1])
        return switches / (len(seq) - 1)


# ==============================
# 特征5：模板向量平均相似度
# ==============================
class TemplateEmbeddingSimilarity(Feature):
    def __init__(self, emb_dim=32):
        super().__init__()
        self.signature = 'TemplateEmbeddingSimilarity'
        self.emb_dim = emb_dim

    def get_val(self, data_seq):
        templates = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            templates.append(FTTreeLite.match_template(msg))
        if len(templates) < 2:
            return 0.0

        # Word2Vec 训练（局部）
        sents = [[t for t in tmpl.split()] for tmpl in templates]
        try:
            w2v = Word2Vec(sents, vector_size=self.emb_dim, window=2, min_count=1, sg=1)
        except Exception:
            return 0.0

        def vec(tmpl):
            toks = tmpl.split()
            vs = [w2v.wv[w] for w in toks if w in w2v.wv]
            return np.mean(vs, axis=0) if vs else np.zeros(self.emb_dim)

        vecs = np.stack([vec(t) for t in templates])
        sims = cosine_similarity(vecs)
        triu = sims[np.triu_indices_from(sims, k=1)]
        return float(np.mean(triu)) if len(triu) > 0 else 0.0


# ==============================
# 特征6：状态码切换熵（同LogAnomaly）
# ==============================
class StatusTransitionEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'StatusTransitionEntropy'

    def get_val(self, data_seq):
        statuses = [r.get('revised_status') for r in data_seq if r.get('revised_status') is not None]
        if len(statuses) < 2:
            return 0.0
        transitions = [(statuses[i], statuses[i+1]) for i in range(len(statuses)-1)]
        c = Counter(transitions)
        total = sum(c.values())
        probs = [v / total for v in c.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)


# ==============================
# 特征7：模板集中度（最近N步模板相似度波动）
# ==============================
class TemplateFocusVariance(Feature):
    def __init__(self, emb_dim=32):
        super().__init__()
        self.signature = 'TemplateFocusVariance'
        self.emb_dim = emb_dim

    def get_val(self, data_seq):
        templates = []
        for r in data_seq:
            msg = f"{r.get('http_method', 'GET')} {r.get('api_endpoint', '')} status={r.get('revised_status', '')}"
            templates.append(FTTreeLite.match_template(msg))
        if len(templates) < 3:
            return 0.0

        sents = [[t for t in tmpl.split()] for tmpl in templates]
        try:
            w2v = Word2Vec(sents, vector_size=self.emb_dim, window=2, min_count=1, sg=1)
        except Exception:
            return 0.0

        def vec(tmpl):
            toks = tmpl.split()
            vs = [w2v.wv[w] for w in toks if w in w2v.wv]
            return np.mean(vs, axis=0) if vs else np.zeros(self.emb_dim)

        vecs = np.stack([vec(t) for t in templates])
        sims = [cosine_similarity(vecs[i:i+1], vecs[i+1:i+2])[0,0] for i in range(len(vecs)-1)]
        return float(np.var(sims)) if sims else 0.0

import pandas as pd
import numpy as np
import math
from collections import defaultdict

class TemplateTemporalDispersion(Feature):
    """
    模板时间离散度特征
    - 衡量同一模板在时间序列中的分布平衡性
    - 计算每个模板出现的时间方差的平均值
    """
    def __init__(self):
        super().__init__()
        self.signature = 'TemplateTemporalDispersion'

    def get_val(self, data_seq):
        if not data_seq or len(data_seq) < 3:
            return 0.0

        # 提取模板 + 时间
        records = []
        for r in data_seq:
            ts = r.get('timestamp')
            if not ts:
                continue
            try:
                t = pd.to_datetime(ts).timestamp()
            except Exception:
                continue
            msg = f"{r.get('http_method','GET')} {r.get('api_endpoint','')} status={r.get('revised_status','')}"
            tmpl = FTTreeLite.match_template(msg)
            records.append((tmpl, t))

        if len(records) < 3:
            return 0.0

        # 模板 -> 时间戳列表
        tmpl_times = defaultdict(list)
        for tmpl, t in records:
            tmpl_times[tmpl].append(t)

        # 每个模板的时间方差
        dispersions = []
        for times in tmpl_times.values():
            if len(times) < 2:
                continue
            dispersions.append(np.var(np.diff(sorted(times))))

        return float(np.mean(dispersions)) if dispersions else 0.0


# ==============================
# 特征8：请求总量
# ==============================
class RequestCountFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'RequestCountFeature'

    def get_val(self, data_seq):
        return float(len(data_seq))

# ==============================
# 特征9：状态码分布熵（异常比例特征）
# ==============================
class StatusCodeEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'StatusCodeEntropy'

    def get_val(self, data_seq):
        statuses = [r.get('revised_status') for r in data_seq if r.get('revised_status') is not None]
        if not statuses:
            return 0.0
        counter = Counter(statuses)
        total = sum(counter.values())
        probs = [v / total for v in counter.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)

# ==============================
# 特征10：5xx 异常比例
# ==============================
class Error5xxRatio(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'Error5xxRatio'

    def get_val(self, data_seq):
        if not data_seq:
            return 0.0
        total = len(data_seq)
        err = sum(1 for r in data_seq if str(r.get('revised_status', '')).startswith('5'))
        return err / total

# ==============================
# 特征11：平均响应长度（如果有 length 字段）
# ==============================
class ResponseLengthMean(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'ResponseLengthMean'

    def get_val(self, data_seq):
        vals = [float(r.get('resp_len', 0)) for r in data_seq if r.get('resp_len') is not None]
        return float(np.mean(vals)) if vals else 0.0

# ==============================
# 特征12：响应长度标准差
# ==============================
class ResponseLengthStd(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'ResponseLengthStd'

    def get_val(self, data_seq):
        vals = [float(r.get('resp_len', 0)) for r in data_seq if r.get('resp_len') is not None]
        return float(np.std(vals)) if vals else 0.0


# ==============================
# APP_FEATURES 扩展注册
# ==============================
APP_FEATURES = [
    # 模板结构类
    TemplateCountFeature(),
    TemplateRepeatRatio(),
    TemplateEntropy(),
    TemplateSwitchRate(),
    TemplateEmbeddingSimilarity(),
    StatusTransitionEntropy(),
    TemplateFocusVariance(),
    TemplateTemporalDispersion(),

    # 数量 / 统计类
    RequestCountFeature(),
    StatusCodeEntropy(),
    Error5xxRatio(),
    ResponseLengthMean(),
    ResponseLengthStd(),
]
