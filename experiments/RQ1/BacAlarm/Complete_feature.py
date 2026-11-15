import numpy as np
from urllib.parse import urlparse, parse_qs
from collections import Counter, defaultdict
import math
import json


class Feature(object):
    def __init__(self):
        self.signature = 'basic_feature'

    def get_val(self, data_seq):
        return 0.0


# ✅ URL 结构相关特征
class UniquePathsCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UniquePathsCount'

    def get_val(self, data_seq):
        unique_paths = set()
        for record in data_seq:
            url = record.get('url', None)
            if url:
                parsed_url = urlparse(url)
                path = parsed_url.path
                unique_paths.add(path)
        return len(unique_paths) if unique_paths else None


class TotalPathsCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TotalPathsCount'

    def get_val(self, data_seq):
        return sum(1 for record in data_seq if record.get('url'))


class UniqueParamsCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UniqueParamsCount'

    def get_val(self, data_seq):
        unique_params = set()
        for record in data_seq:
            url = record.get('url')
            if url:
                parsed_url = urlparse(url)
                query_params = parse_qs(parsed_url.query)
                unique_params.update(query_params.keys())
        return len(unique_params) if unique_params else None


class TotalParamsCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'TotalParamsCount'

    def get_val(self, data_seq):
        return sum(len(parse_qs(urlparse(record.get('url')).query)) for record in data_seq if record.get('url'))


class ConsecutiveRepeats(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'ConsecutiveRepeats'

    def get_val(self, data_seq):
        count = 0
        last_path = None
        for record in data_seq:
            url = record.get('url')
            if url:
                path = urlparse(url).path
                if path == last_path:
                    count += 1
                last_path = path
        return count if count else None


class AvgPathDepth(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'AvgPathDepth'

    def get_val(self, data_seq):
        depths = []
        for record in data_seq:
            url = record.get('url')
            if url:
                parsed = urlparse(url)
                path = parsed.path
                depth = path.count('/') if '%2F' not in url else url.count('%2F')
                depths.append(depth)
        return np.mean(depths) if depths else None


class StdPathLength(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'StdPathLength'

    def get_val(self, data_seq):
        lengths = [len(urlparse(record.get('url')).path) for record in data_seq if record.get('url')]
        return np.std(lengths) if lengths else None


class AvgParamCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'AvgParamCount'

    def get_val(self, data_seq):
        counts = [len(parse_qs(urlparse(record.get('url')).query)) for record in data_seq if record.get('url')]
        return np.mean(counts) if counts else None


class StdParamCount(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'StdParamCount'

    def get_val(self, data_seq):
        counts = [len(parse_qs(urlparse(record.get('url')).query)) for record in data_seq if record.get('url')]
        return np.std(counts) if counts else None


class AvgPathLength(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'AvgPathLength'

    def get_val(self, data_seq):
        lengths = [len(urlparse(record.get('url')).path) for record in data_seq if record.get('url')]
        return np.mean(lengths) if lengths else None


class StdPathDepth(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'StdPathDepth'

    def get_val(self, data_seq):
        depths = []
        for record in data_seq:
            url = record.get('url')
            if url:
                parsed = urlparse(url)
                path = parsed.path
                depth = path.count('/') if '%2F' not in url else url.count('%2F')
                depths.append(depth)
        return np.std(depths) if depths else None


class UniquenessRatio(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'UniquenessRatio'

    def get_val(self, data_seq):
        paths = [urlparse(record.get('url')).path for record in data_seq if record.get('url')]
        return len(set(paths)) / len(paths) if paths else None


# ✅ 状态码特征
class StatusCodeDiversity(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_code_diversity'

    def get_val(self, data_seq):
        statuses = {rec.get('revised_status') for rec in data_seq if rec.get('revised_status') is not None}
        return len(statuses)


class Status200FocusEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_200_focus_entropy'

    def get_val(self, data_seq):
        positions = [i for i, rec in enumerate(data_seq) if rec.get('revised_status') == 200]
        total_len = len(data_seq)
        if not positions or total_len < 2:
            return 0.0
        num_bins = 5
        bin_counts = [0] * num_bins
        for pos in positions:
            bin_index = min(int(pos / total_len * num_bins), num_bins - 1)
            bin_counts[bin_index] += 1
        total = sum(bin_counts)
        probs = [count / total for count in bin_counts if count > 0]
        return -sum(p * math.log2(p) for p in probs)


class Status403FocusEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_403_focus_entropy'

    def get_val(self, data_seq):
        positions = [i for i, rec in enumerate(data_seq) if rec.get('revised_status') == 403]
        total_len = len(data_seq)
        if not positions or total_len < 2:
            return 0.0
        num_bins = 5
        bin_counts = [0] * num_bins
        for pos in positions:
            bin_index = min(int(pos / total_len * num_bins), num_bins - 1)
            bin_counts[bin_index] += 1
        total = sum(bin_counts)
        probs = [count / total for count in bin_counts if count > 0]
        return -sum(p * math.log2(p) for p in probs)


class Status404FocusEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_404_focus_entropy'

    def get_val(self, data_seq):
        positions = [i for i, rec in enumerate(data_seq) if rec.get('revised_status') == 404]
        total_len = len(data_seq)
        if not positions or total_len < 2:
            return 0.0
        num_bins = 5
        bin_counts = [0] * num_bins
        for pos in positions:
            bin_index = min(int(pos / total_len * num_bins), num_bins - 1)
            bin_counts[bin_index] += 1
        total = sum(bin_counts)
        probs = [count / total for count in bin_counts if count > 0]
        return -sum(p * math.log2(p) for p in probs)


# ✅ HTTP 方法与状态码熵特征
class HttpMethodEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'http_method_entropy'

    def get_val(self, data_seq):
        methods = [record.get('http_method') for record in data_seq if record.get('http_method')]
        total = len(methods)
        if total == 0:
            return 0.0
        counter = Counter(methods)
        probs = [count / total for count in counter.values()]
        return -sum(p * math.log2(p) for p in probs)


class StatusCodeEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_code_entropy'

    def get_val(self, data_seq):
        codes = [record.get('revised_status') for record in data_seq if record.get('revised_status')]
        total = len(codes)
        if total == 0:
            return 0.0
        counter = Counter(codes)
        probs = [count / total for count in counter.values()]
        return -sum(p * math.log2(p) for p in probs)


class StatusCodeTransitionEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'status_code_transition_entropy'

    def get_val(self, data_seq):
        statuses = [rec.get('revised_status') for rec in data_seq if rec.get('revised_status') is not None]
        if len(statuses) < 2:
            return 0.0
        transitions = [(statuses[i], statuses[i + 1]) for i in range(len(statuses) - 1)]
        total = len(transitions)
        trans_counts = Counter(transitions)
        probs = [count / total for count in trans_counts.values()]
        return -sum(p * math.log2(p) for p in probs if p > 0)


class URLPathTransitionEntropy(Feature):
    def __init__(self):
        super().__init__()
        self.signature = 'url_path_transition_entropy'

    def get_val(self, data_seq):
        paths = []
        for record in data_seq:
            url = record.get('url', None)
            if url:
                try:
                    parsed = urlparse(url)
                    path = parsed.path
                    if path:
                        paths.append(path)
                except Exception:
                    continue

        if len(paths) < 2:
            return 0.0

        transition_counts = defaultdict(lambda: defaultdict(int))
        for i in range(len(paths) - 1):
            curr, nxt = paths[i], paths[i + 1]
            transition_counts[curr][nxt] += 1

        total_entropy = 0.0
        for to_dict in transition_counts.values():
            total = sum(to_dict.values())
            probs = [count / total for count in to_dict.values()]
            total_entropy += -sum(p * math.log2(p) for p in probs)

        return total_entropy / len(transition_counts) if transition_counts else 0.0


APP_FEATURES = [
    UniquePathsCount(),
    TotalPathsCount(),
    UniqueParamsCount(),
    TotalParamsCount(),
    ConsecutiveRepeats(),
    AvgPathDepth(),
    StdPathLength(),
    AvgParamCount(),
    StdParamCount(),
    AvgPathLength(),
    StdPathDepth(),
    # UniquenessRatio(),

    StatusCodeDiversity(),
    Status200FocusEntropy(),
    Status403FocusEntropy(),
    Status404FocusEntropy(),

    HttpMethodEntropy(),
    StatusCodeEntropy(),
    StatusCodeTransitionEntropy(),
    URLPathTransitionEntropy()
]
