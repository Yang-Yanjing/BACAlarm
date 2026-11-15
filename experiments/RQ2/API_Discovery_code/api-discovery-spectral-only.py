# -*- coding: utf-8 -*-
import sys
import os
import warnings

# 设置输出编码为UTF-8，解决IDE中文乱码问题
if sys.platform.startswith('win'):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    # 设置环境变量
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# 添加日志配置
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
import json
import re
from collections import defaultdict
from urllib.parse import urlparse, parse_qs
import xml.etree.ElementTree as ET
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity, rbf_kernel
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# 添加缓存装饰器用于优化重复计算
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_urlparse(url):
    """缓存URL解析结果以提高性能"""
    return urlparse(url)

@lru_cache(maxsize=1000)
def cached_re_match(pattern, string):
    """缓存正则表达式匹配结果以提高性能"""
    return re.match(pattern, string)


def extract_query_params(url):
    parsed_url = urlparse(url)
    query_string = parsed_url.query
    query_params = parse_qs(query_string)
    query_params_single_value = {k: v[-1] for k, v in query_params.items()}
    return query_params_single_value


def extract_xml_rpc_request_details(xml_string):
    try:
        root = ET.fromstring(xml_string)
        method_name_element = root.find('methodName')
        if method_name_element is None:
            return None, []
        method_name = method_name_element.text or ""
        params = []
        params_element = root.find('params')
        if params_element is None:
            return method_name, params

        for param in params_element.findall('param'):
            value_element = param.find('value')
            if value_element is None:
                continue
            child_elements = list(value_element)
            if not child_elements:
                continue
            value_element = child_elements[0]
            
            if value_element.tag == 'string':
                params.append(value_element.text or "")
            elif value_element.tag == 'int':
                try:
                    params.append(int(value_element.text or "0"))
                except ValueError:
                    params.append(0)
            else:
                params.append(value_element.text or "")
        return method_name, params
    except ET.ParseError:
        logger.warning("无法解析XML字符串")
        return None, []


def data_processing(data, content_type, bound):
    if content_type == "application/x-www-form-urlencoded":
        data = [d.split("=") for d in data.split("&")]
        data_dict = {}
        for item in data:
            data_dict[item[0]] = item[1]
        return (data_dict)
    elif content_type == "multipart/form-data":
        lines = data.split("\n")
        final_dict = {}
        final_data = None
        for line in lines:
            if bound in line: continue
            if ':' in line:
                dline = [d.split("=") for d in data.split(";")]
                for item in dline:
                    final_dict[item[0]] = item[1]
            else:
                final_data = line
        return (final_dict, final_data)
    elif content_type == "application/json":
        try:
            if data.strip().startswith("{'img"):
                return None
        except AttributeError:
            return None
        data_as_json_string = json.dumps(eval(data))
        data_dict = json.loads(data_as_json_string)
        return data_dict
    elif content_type == "text/xml":
        method_name, p = extract_xml_rpc_request_details(data)
        return (method_name, p)


def is_id_pattern(part, previous_part=None, previous_parts=None, learned_patterns=None):
    """判断URL路径部分是否符合ID模式"""
    non_id_parts = {
        'v1', 'v2', 'v3', 'v4', 'v5', 'api',
        'users', 'admin', 'auth', 'login', 'logout', 'register',
        'products', 'orders', 'items', 'resources', 'docs', 'swagger',
        'status', 'health', 'ping', 'info', 'metrics', 'stats',
        'get', 'list', 'create', 'update', 'delete', 'edit', 'view', 'add', 'remove'
    }
    
    if part.lower() in non_id_parts:
        return False, None
        
    if re.match(r'^(api-)?v\d+$', part, re.IGNORECASE):
        return False, None
    
    if previous_parts and len(previous_parts) >= 2:
        if previous_parts[-2:] == ['user', 'name'] and re.match(r'^user[A-Z]$', part):
            return True, "username"
        if previous_parts[-2:] == ['user', 'name']:
            return True, "username"
            
    if learned_patterns:
        for pattern, id_type in learned_patterns.items():
            if re.match(pattern, part):
                return True, id_type
    
    known_patterns = {
        r'^tid\d+$': 'teacher_id',
        r'^USN\d+$': 'student_id',
        r'^user\d+$': 'user_id',
        r'^item\d+$': 'item_id',
        r'^order\d+$': 'order_id',
        r'^cust\d+$': 'customer_id',
        r'^prod\d+$': 'product_id',
        r'^(id|ID)\d+$': 'general_id',
    }
    
    for pattern, id_type in known_patterns.items():
        if re.match(pattern, part):
            return True, id_type
    
    if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', part):
        return True, 'uuid'
    
    if re.match(r'^[a-zA-Z0-9]{16}$', part) and any(c.isalpha() for c in part) and any(c.isdigit() for c in part):
        return True, 'short_uuid'
        
    if part.isdigit():
        id_contexts = {
            'user': 'user_id', 'customer': 'customer_id', 'order': 'order_id',
            'product': 'product_id', 'item': 'item_id', 'resource': 'resource_id',
            'memo': 'memo_id', 'teacher': 'teacher_id', 'student': 'student_id',
            'class': 'class_id', 'course': 'course_id', 'id': 'general_id'
        }
        
        if previous_part and previous_part.lower() in id_contexts:
            return True, id_contexts[previous_part.lower()]
        return True, 'numeric_id'
    
    match = re.match(r'^[a-zA-Z]+[\-_]?\d+$', part)
    if match:
        prefix_match = re.match(r'^([a-zA-Z]+)', part)
        if prefix_match is not None:
            prefix = prefix_match.group(1).lower()
        else:
            prefix = ""
        
        prefix_mapping = {
            'user': 'user_id', 'usr': 'user_id', 'cust': 'customer_id',
            'prod': 'product_id', 'item': 'item_id', 'ord': 'order_id', 'id': 'general_id'
        }
        
        if prefix in ['v', 'api']:
            return False, None
            
        id_type = prefix_mapping.get(prefix, f"{prefix}_id")
        return True, id_type
    
    return False, None


def extract_key_value(df):
    """提取API关键信息，并规范化URL"""
    all_url_paths = []
    for _, row in df.iterrows():
        url = row.values[1]
        if url and isinstance(url, str):
            parsed_url = cached_urlparse(url)
            all_url_paths.append(parsed_url.path)
    
    known_ids, learned_patterns = analyze_id_patterns(all_url_paths)
    logger.info(f"自动学习到以下ID模式:")
    for id_type, data in known_ids.items():
        logger.info(f"  - {id_type}: {data['pattern']} (例如: {', '.join(data['examples'][:3])})")
    
    site_dict = defaultdict(lambda: defaultdict(list))
    index = 0
    for _, row in df.iterrows():
        row = row.values
        method, url, header, data = row[0], row[1], row[2], row[3]

        if not url or not isinstance(url, str) or pd.isna(url):
            continue
            
        try:
            parsed_url = cached_urlparse(url)
        except Exception as e:
            logger.warning(f"警告: 无法解析URL '{url}': {e}")
            continue
            
        if parsed_url.path == '/':
            continue
            
        if 'index.php' in url.lower():
            continue

        static_extensions = (
            '.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff', '.woff2', 
            '.ttf', '.eot', '.webp', '.xml', '.rss', '.bmp', '.tif', '.tiff', '.pdf', '.doc', 
            '.docx', '.xls', '.xlsx', '.ppt', '.pptx', '.zip', '.rar', '.7z', '.tar', '.gz', 
            '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv'
        )
        if url.endswith(static_extensions) or 'rss.xml' in url.lower():
            continue
            
        static_path_patterns = (
            '/assets/', '/static/', '/images/', '/img/', '/icons/', '/logo/', '/_assets/',
            '/css/', '/js/', '/fonts/', '/media/', '/videos/', '/audio/', '/docs/', '/files/',
            '/public/', '/resources/', '/content/', '/themes/', '/skins/', '/templates/',
            '/avatars/', '/thumbnails/', '/banners/', '/icons/', '/favicons/', '/packages/'
        )
        path_lower = parsed_url.path.lower()
        
        if any(pattern in path_lower for pattern in static_path_patterns):
            if url.endswith(static_extensions) or re.search(
                r'\.(svg|png|jpg|jpeg|gif|ico|webp|css|js|woff|woff2|ttf|eot|bmp|tif|tiff|pdf|'
                r'doc|docx|xls|xlsx|ppt|pptx|zip|rar|7z|tar|gz|mp3|mp4|avi|mov|wmv|flv|mkv)$', 
                url, re.IGNORECASE
            ):
                continue
                
        special_static_patterns = (
            'cloudflarestorage.com', 's3.amazonaws.com', 'azureedge.net', 
            'googleapis.com', 'gstatic.com', 'cloudfront.net'
        )
        if any(pattern in url.lower() for pattern in special_static_patterns):
            if ('_assets' in path_lower or 'assets' in path_lower) and url.endswith('.svg'):
                continue
            icon_logo_patterns = ['icon', 'logo', 'avatar', 'image', 'favicon', 'symbol', 'badge', 'button']
            if any(icon_pattern in url.lower() for icon_pattern in icon_logo_patterns):
                continue

        static_resource_keywords = [
            'icon', 'logo', 'avatar', 'image', 'favicon', 'symbol', 'badge', 'button',
            'font', 'css', 'js', 'script', 'style', 'theme', 'skin', 'template',
            'package', 'lib', 'library', 'vendor', 'thirdparty'
        ]
        if any(keyword in url.lower() for keyword in static_resource_keywords):
            if url.endswith(static_extensions):
                continue
            path_lower = parsed_url.path.lower()
            if any(path_lower.endswith('/' + keyword) for keyword in ['icon', 'logo', 'avatar', 'image', 'favicon']):
                continue
                
        has_content_type = False
        content_type = ''
        if header and isinstance(header, str):
            header_dict = {}
            
            # 尝试解析字典格式的header（如果header是字典字符串）
            try:
                import ast
                parsed_header = ast.literal_eval(header)
                if isinstance(parsed_header, dict):
                    header_dict = parsed_header
            except (ValueError, SyntaxError):
                # 如果不是字典格式，尝试按行解析
                for line in header.split('\n'):
                    if ':' in line:
                        key, value = line.split(':', 1)
                        header_dict[key.strip()] = value.strip()
            
            # 查找Content-Type字段（不区分大小写）
            for key, value in header_dict.items():
                if key.lower() == 'content-type':
                    has_content_type = True
                    content_type = value
                    break
            
            if not has_content_type:
                continue
                
            static_content_types = [
                'text/css', 'image/png', 'image/jpeg', 'image/gif', 'application/javascript',
                'font/woff', 'font/woff2', 'image/webp', 'text/html', 'application/xml',
                'application/rss+xml', 'image/svg+xml', 'image/x-icon', 'image/vnd.microsoft.icon',
                'font/ttf', 'font/eot', 'application/font-woff', 'application/font-woff2',
                'application/vnd.ms-fontobject', 'image/bmp', 'image/tiff', 'application/pdf',
                'application/msword', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                'application/vnd.ms-excel', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                'application/vnd.ms-powerpoint', 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
                'application/zip', 'application/x-rar-compressed', 'application/x-7z-compressed',
                'application/gzip', 'application/x-tar', 'audio/mpeg', 'video/mp4', 'video/x-msvideo',
                'video/quicktime', 'video/x-flv', 'video/webm'
            ]
            if any(ct in content_type.lower() for ct in static_content_types):
                continue
        else:
            continue

        path_parts = parsed_url.path.split('/')
        normalized_path_parts = []
        non_empty_parts = [p for p in path_parts if p]
        
        for i, part in enumerate(path_parts):
            if not part:
                normalized_path_parts.append(part)
                continue
                
            previous_part = path_parts[i-1] if i > 0 else None
            current_idx = non_empty_parts.index(part) if part in non_empty_parts else -1
            previous_parts = non_empty_parts[:current_idx] if current_idx > 0 else []
            
            is_id, id_type = is_id_pattern(part, previous_part, previous_parts, learned_patterns)
            
            if is_id:
                normalized_path_parts.append(f"{{{id_type}}}")
            else:
                normalized_path_parts.append(part)
        
        normalized_path = '/'.join(normalized_path_parts)
        if not normalized_path.startswith('/'):
            normalized_path = '/' + normalized_path
            
        if normalized_path != '/' and normalized_path.endswith('/'):
            normalized_path = normalized_path[:-1]
            
        normalized_url = parsed_url._replace(path=normalized_path, query='').geturl()
        url_parameter = extract_query_params(url)
        
        if 'creatorUsername' in url_parameter:
            url_parameter['creatorUsername'] = '{username}'
            
        url = normalized_url
        host = parsed_url.netloc

        flag = True
        if index >= 2442:
            flag = False
        site_dict[host][url].append((method, url_parameter, header, data, index, flag))
        index += 1
    return site_dict


def create_feature_vector(method, url, url_parameter, header, data):
    """创建通用的特征向量"""
    features = []
    
    # 1. HTTP Method特征
    method_mapping = {'GET': 0, 'POST': 1, 'PUT': 2, 'DELETE': 3, 'PATCH': 4}
    features.append(method_mapping.get(method, 5))
    
    # 2. URL路径结构特征
    path = urlparse(url).path
    path_segments = [p for p in path.split('/') if p]
    
    features.append(len(path_segments))
    features.append(len(path))
    
    if path_segments:
        avg_segment_length = sum(len(seg) for seg in path_segments) / len(path_segments)
        max_segment_length = max(len(seg) for seg in path_segments)
        min_segment_length = min(len(seg) for seg in path_segments)
    else:
        avg_segment_length = 0
        max_segment_length = 0
        min_segment_length = 0
    
    features.append(avg_segment_length)
    features.append(max_segment_length)
    features.append(min_segment_length)
    
    id_segments = sum(1 for seg in path_segments if seg.startswith('{') and seg.endswith('}'))
    features.append(id_segments)
    features.append(id_segments / max(1, len(path_segments)))
    
    alpha_count = sum(1 for c in path if c.isalpha())
    digit_count = sum(1 for c in path if c.isdigit())
    special_count = sum(1 for c in path if c in '/_-.')
    
    features.append(alpha_count / max(1, len(path)))
    features.append(digit_count / max(1, len(path)))
    features.append(special_count / max(1, len(path)))
    
    # 3. 查询参数特征
    features.append(len(url_parameter))
    
    if url_parameter:
        param_lengths = [len(str(v)) for v in url_parameter.values()]
        param_key_lengths = [len(str(k)) for k in url_parameter.keys()]
        
        features.append(sum(param_lengths) / len(param_lengths))
        features.append(max(param_lengths))
        features.append(sum(param_key_lengths) / len(param_key_lengths))
    else:
        features.extend([0, 0, 0])
    
    # 4. Header特征
    header_dict = {}
    if header and isinstance(header, str):
        # 尝试解析字典格式的header
        try:
            import ast
            parsed_header = ast.literal_eval(header)
            if isinstance(parsed_header, dict):
                header_dict = parsed_header
        except (ValueError, SyntaxError):
            # 如果不是字典格式，尝试按行解析
            for line in header.split('\n'):
                if ':' in line:
                    key, value = line.split(':', 1)
                    header_dict[key.strip()] = value.strip()
    
    # Content-Type（不区分大小写）
    content_type = ''
    for key, value in header_dict.items():
        if key.lower() == 'content-type':
            content_type = value
            break
    content_type_mapping = {
        'application/json': 0,
        'application/x-www-form-urlencoded': 1,
        'multipart/form-data': 2,
        'text/xml': 3
    }
    features.append(content_type_mapping.get(content_type, 4))
    features.append(len(header_dict))
    
    auth_keywords = ['authorization', 'auth', 'token', 'key', 'bearer']
    auth_present = any(any(keyword in k.lower() for keyword in auth_keywords) 
                      for k in header_dict.keys())
    features.append(1 if auth_present else 0)
    
    # 5. 请求体特征
    if data:
        if isinstance(data, dict):
            features.append(len(data))
            
            if data:
                value_lengths = [len(str(v)) for v in data.values()]
                key_lengths = [len(str(k)) for k in data.keys()]
                
                features.append(sum(value_lengths) / len(value_lengths))
                features.append(sum(key_lengths) / len(key_lengths))
                
                complexity = sum(1 for v in data.values() if isinstance(v, (dict, list)))
                features.append(complexity)
                features.append(complexity / len(data))
            else:
                features.extend([0, 0, 0, 0])
        else:
            data_length = len(str(data))
            features.append(1)
            features.append(data_length)
            features.append(data_length)
            features.append(0)
            features.append(0)
    else:
        features.extend([0, 0, 0, 0, 0])
    
    return np.array(features, dtype=np.float32)


def cluster_with_spectral(url_dict, n_clusters=None):
    """简化版谱聚类：直接对所有请求聚类，不做预分组"""
    # 收集所有流量数据，不进行预分组
    all_traffic = []
    all_vectors = []
    
    for url, traffic_list in url_dict.items():
        for traffic in traffic_list:
            method, url_parameter, header, data, index, flag = traffic
            vector = create_feature_vector(method, url, url_parameter, header, data)
            if vector is not None and not np.isnan(vector).any():
                all_vectors.append(vector)
                all_traffic.append((index, flag, method, url, url_parameter, header, data))
    
    if len(all_vectors) < 2:
        res = {0: all_traffic}
        return res
    
    logger.info(f"收集到 {len(all_vectors)} 个API请求")
    
    all_vectors = np.array(all_vectors)
    
    # 替换任何可能的NaN值
    all_vectors = np.nan_to_num(all_vectors, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # 简单的特征标准化
    scaler = StandardScaler()
    scaled_vectors = scaler.fit_transform(all_vectors)
    
    # 再次检查并处理NaN
    scaled_vectors = np.nan_to_num(scaled_vectors, nan=0.0, posinf=1e6, neginf=-1e6)
    
    # 简单固定的聚类数策略
    if n_clusters is None:
        # 使用简单的平方根法则
        n_clusters = max(int(np.sqrt(len(scaled_vectors))), 2)
    
    n_clusters = min(n_clusters, len(scaled_vectors))
    
    logger.info(f"使用谱聚类，聚类数: {n_clusters}")
    
    # 使用简单的余弦相似度（不用RBF核）
    affinity_matrix = cosine_similarity(scaled_vectors)
    
    # 确保相似度矩阵没有NaN或无穷大
    affinity_matrix = np.nan_to_num(affinity_matrix, nan=0.0, posinf=1.0, neginf=0.0)
    
    # 确保相似度矩阵是对称的且对角线为1
    affinity_matrix = (affinity_matrix + affinity_matrix.T) / 2
    np.fill_diagonal(affinity_matrix, 1.0)
    
    # 将负值设为0（余弦相似度应该在0-1之间）
    affinity_matrix = np.maximum(affinity_matrix, 0)
    
    # 执行基础版谱聚类
    spectral = SpectralClustering(
        n_clusters=n_clusters,
        affinity='precomputed',
        assign_labels='discretize',  # 使用更简单的discretize方法
        random_state=42
    )
    
    labels = spectral.fit_predict(affinity_matrix)
    
    # 简单统计
    unique_labels = len(set(labels))
    logger.info(f"谱聚类完成，簇数: {unique_labels}")
    
    # 组织聚类结果
    res = defaultdict(list)
    for i, label in enumerate(labels):
        res[int(label)].append(all_traffic[i])
    
    return dict(res)


def analyze_id_patterns(url_paths):
    """分析URL路径集合以自动发现ID模式"""
    all_path_parts = []
    for url_path in url_paths:
        parts = [p for p in url_path.split('/') if p]
        all_path_parts.extend(parts)
    
    part_counter = {}
    for part in all_path_parts:
        if part not in part_counter:
            part_counter[part] = 0
        part_counter[part] += 1
    
    potential_patterns = {}
    known_ids = {}
    
    non_id_parts = {
        'v1', 'v2', 'v3', 'v4', 'v5', 'api',
        'users', 'admin', 'auth', 'login', 'logout', 'register',
        'products', 'orders', 'items', 'resources', 'docs', 'swagger',
        'status', 'health', 'ping', 'info', 'metrics', 'stats',
        'get', 'list', 'create', 'update', 'delete', 'edit', 'view', 'add', 'remove'
    }
    
    id_patterns = [
        (r'^\d+$', 'numeric_id'),
        (r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', 'uuid'),
        (r'^[a-zA-Z]+\d+$', 'prefixed_id'),
        (r'^[a-zA-Z]+[\-_\.]\d+$', 'separated_id'),
        (r'^[A-Za-z0-9]{6,}$', 'alphanumeric_id')
    ]
    
    prefix_counter = {}
    for part in all_path_parts:
        if part.lower() in non_id_parts:
            continue
            
        if re.match(r'^(api-)?v\d+$', part, re.IGNORECASE):
            continue
            
        for pattern, type_name in id_patterns:
            if re.match(pattern, part):
                if type_name == 'prefixed_id':
                    prefix_match = re.match(r'^([a-zA-Z]+)', part)
                    if prefix_match is not None:
                        prefix = prefix_match.group(1).lower()
                    else:
                        prefix = ""
                    
                    if prefix in ['v', 'api']:
                        continue
                        
                    if prefix not in prefix_counter:
                        prefix_counter[prefix] = {"count": 0, "examples": []}
                    prefix_counter[prefix]["count"] += 1
                    if len(prefix_counter[prefix]["examples"]) < 5:
                        prefix_counter[prefix]["examples"].append(part)
    
    for prefix, data in prefix_counter.items():
        if data["count"] >= 3:
            pattern = f'^{prefix}\\d+$'
            id_type = f"{prefix}_id"
            potential_patterns[pattern] = id_type
            known_ids[id_type] = {"pattern": pattern, "examples": data["examples"]}
    
    return known_ids, potential_patterns


def main():
    """主函数，执行API资产发现流程"""
    try:
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        excel_file = os.path.join(current_dir, "Humhub1.xlsx")
        
        if not os.path.exists(excel_file):
            logger.error(f"Excel文件不存在: {excel_file}")
            return
            
        logger.info(f"正在读取Excel文件: {excel_file}")
        df = pd.read_excel(excel_file)
        logger.info(f"成功读取 {len(df)} 行数据")

        logger.info("开始提取API基本信息...")
        site_dict = extract_key_value(df)
        
        logger.info("使用谱聚类进行分组...")
        all_clustered_apis = {}
        for host, url_dict in site_dict.items():
            logger.info(f"处理站点: {host}")
            clustered_data = cluster_with_spectral(url_dict)
            all_clustered_apis[host] = clustered_data
        
        # 输出统计信息
        logger.info("\n==== 谱聚类结果统计 ====")
        total_apis = 0
        total_clusters = 0
        
        for host, clusters in all_clustered_apis.items():
            host_apis = sum(len(traffic_list) for traffic_list in clusters.values())
            host_clusters = len(clusters)
            total_apis += host_apis
            total_clusters += host_clusters
            
            logger.info(f"\n站点: {host}")
            logger.info(f"  聚类数量: {host_clusters}")
            logger.info(f"  API请求数: {host_apis}")
            logger.info(f"  平均每簇请求数: {host_apis/host_clusters:.2f}")
            
            # 打印所有聚类的详细信息
            sorted_clusters = sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True)
            logger.info(f"\n  所有聚类详情:")
            for i, (cluster_id, traffic_list) in enumerate(sorted_clusters, 1):
                if traffic_list:
                    method_count = defaultdict(int)
                    urls = []
                    for traffic in traffic_list:
                        index, flag, method, url, url_parameter, header, data = traffic
                        method_count[method] += 1
                        urls.append(url)
                    
                    url_counter = defaultdict(int)
                    for url in urls:
                        url_counter[url] += 1
                    primary_url = max(url_counter.items(), key=lambda x: x[1])[0]
                    
                    method_dist = ", ".join([f"{method}({count})" for method, count in sorted(method_count.items())])
                    
                    logger.info(f"    聚类 {cluster_id} (共{len(traffic_list)}个请求):")
                    logger.info(f"      主路径: {primary_url}")
                    logger.info(f"      HTTP方法分布: {method_dist}")
        
        logger.info("\n==== 总体统计 ====")
        logger.info(f"总聚类数: {total_clusters}")
        logger.info(f"总API请求数: {total_apis}")
        if total_clusters > 0:
            logger.info(f"平均每簇请求数: {total_apis/total_clusters:.2f}")
        
        logger.info("\n谱聚类分析完成！")
        
    except Exception as e:
        logger.error(f"程序执行过程中发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()

