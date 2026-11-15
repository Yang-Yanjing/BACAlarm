import numpy as np
import json
import math
from urllib.parse import urlparse, parse_qs
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer


# ✅ 统一特征基类
class Feature(object):
    def __init__(self):
        self.signature = 'basic_feature'

    def get_val(self, data_seq):
        return 0.0


# ✅ URL结构统计：路径深度、参数数量、参数长度
class UrlStructureFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UrlStructureFeature'

    def get_val(self, data_seq):
        depths, param_counts, param_lengths = [], [], []
        for record in data_seq:
            url = record.get('url', '')
            if not url:
                continue
            parsed = urlparse(url)
            path_tokens = [p for p in parsed.path.split('/') if p]
            params = parse_qs(parsed.query)
            depths.append(len(path_tokens))
            param_counts.append(len(params))
            for vlist in list(params.values())[:3]:
                if vlist:
                    param_lengths.append(len(vlist[0]))
        if not depths:
            return 0.0
        return np.mean(depths) + np.mean(param_counts or [0]) + np.mean(param_lengths or [0])


# ✅ Header信息统计：主要Header字段的平均长度
class HeaderLengthFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'HeaderLengthFeature'

    def get_val(self, data_seq):
        auth_lens, cookie_lens, ua_lens, ref_lens = [], [], [], []
        for record in data_seq:
            header = record.get('header', {})
            if isinstance(header, str):
                try:
                    header = json.loads(header)
                except:
                    header = {}
            if not isinstance(header, dict):
                continue
            auth_lens.append(len(header.get('Authorization', '')))
            cookie_lens.append(len(header.get('Cookie', '')))
            ua_lens.append(len(header.get('User-Agent', '')))
            ref_lens.append(len(header.get('Referer', '')))
        total = auth_lens + cookie_lens + ua_lens + ref_lens
        return np.mean(total) if total else 0.0


# ✅ Body长度平均值
class BodyLengthFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'BodyLengthFeature'

    def get_val(self, data_seq):
        lengths = []
        for record in data_seq:
            body = record.get('data', '')
            if isinstance(body, dict):
                body = json.dumps(body)
            lengths.append(len(str(body)))
        return np.mean(lengths) if lengths else 0.0


# ✅ 敏感词比例特征
class SensitiveKeywordRatio(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'SensitiveKeywordRatio'
        self.keywords = ['admin', 'password', 'secret', 'token']

    def get_val(self, data_seq):
        total_params, hit = 0, 0
        for record in data_seq:
            url = record.get('url', '')
            if not url:
                continue
            params = parse_qs(urlparse(url).query)
            for k, vals in params.items():
                total_params += 1
                for val in vals:
                    for kw in self.keywords:
                        if kw in val.lower():
                            hit += 1
        return hit / total_params if total_params else 0.0


# ✅ 响应码熵特征
class ResponseCodeEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'ResponseCodeEntropy'

    def get_val(self, data_seq):
        codes = [r.get('revised_status') or r.get('response_code') for r in data_seq if
                 r.get('revised_status') or r.get('response_code')]
        if not codes:
            return 0.0
        counter = Counter(codes)
        total = sum(counter.values())
        probs = [v / total for v in counter.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)


# ✅ 分类特征稀疏度 (TF-IDF Diversity)
class CategoricalTfidfDiversity(Feature):
    def __init__(self, tfidf_dim=500):
        super().__init__()
        self.signature = 'CategoricalTfidfDiversity'
        self.tfidf_dim = tfidf_dim

    def get_val(self, data_seq):
        cat_tokens = []
        for record in data_seq:
            parts = []
            url = record.get('url', '')
            if url:
                parsed = urlparse(url)
                params = list(parse_qs(parsed.query).keys())
                parts += params
            header = record.get('header', {})
            if isinstance(header, str):
                try:
                    header = json.loads(header)
                except:
                    header = {}
            if isinstance(header, dict):
                parts += [f"header_{k}_{v}" for k, v in header.items()]
            body = record.get('data', '')
            if isinstance(body, dict):
                parts += [f"body_key_{k}" for k in body.keys()]
            elif isinstance(body, str):
                try:
                    js = json.loads(body)
                    if isinstance(js, dict):
                        parts += [f"body_key_{k}" for k in js.keys()]
                except:
                    continue
            cat_tokens.append(" ".join(parts))

        if not cat_tokens:
            return 0.0
        try:
            tfidf = TfidfVectorizer(max_features=self.tfidf_dim)
            mat = tfidf.fit_transform(cat_tokens).toarray()
            return float(np.mean(np.count_nonzero(mat, axis=1)))
        except:
            return 0.0


# ✅ URL参数名数量方差
class UrlParamVarFeature(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UrlParamVarFeature'

    def get_val(self, data_seq):
        param_counts = []
        for record in data_seq:
            url = record.get('url', '')
            if not url:
                continue
            parsed = urlparse(url)
            params = parse_qs(parsed.query)
            param_counts.append(len(params))
        return np.var(param_counts) if param_counts else 0.0


# ✅ UA多样性
class UserAgentVariety(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UserAgentVariety'

    def get_val(self, data_seq):
        uas = set()
        for record in data_seq:
            header = record.get('header', {})
            if isinstance(header, str):
                try:
                    header = json.loads(header)
                except:
                    header = {}
            if isinstance(header, dict):
                ua = header.get('User-Agent')
                if ua:
                    uas.add(ua)
        return len(uas)


# ✅ 最终拼接
APP_FEATURES = [
    UrlStructureFeature(),
    HeaderLengthFeature(),
    BodyLengthFeature(),
    SensitiveKeywordRatio(),
    ResponseCodeEntropy(),
    CategoricalTfidfDiversity(),
    UrlParamVarFeature(),
    UserAgentVariety()
]
