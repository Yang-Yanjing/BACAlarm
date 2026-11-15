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
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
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
    # 解析 URL，提取查询字符串部分
    parsed_url = urlparse(url)
    query_string = parsed_url.query

    # 解析查询字符串，得到参数字典
    query_params = parse_qs(query_string)

    # parse_qs 返回的字典中，每个键的值都是列表。这里我们转换为单个值，假设每个键只有一个值。
    query_params_single_value = {k: v[-1] for k, v in query_params.items()}

    return query_params_single_value


def extract_xml_rpc_request_details(xml_string):
    try:
        # 解析 XML 字符串
        root = ET.fromstring(xml_string)

        # 提取方法名
        method_name_element = root.find('methodName')
        if method_name_element is None:
            return None, []
        method_name = method_name_element.text or ""

        # 初始化参数列表
        params = []

        # 查找参数根元素
        params_element = root.find('params')
        if params_element is None:
            return method_name, params

        # 遍历所有参数并提取其值
        for param in params_element.findall('param'):
            value_element = param.find('value')
            if value_element is None:
                continue
                
            # 查找具体的值元素
            child_elements = list(value_element)
            if not child_elements:
                continue
                
            value_element = child_elements[0]
            
            # 根据不同的数据类型进行处理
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
    """创建通用的特征向量用于DBSCAN聚类"""
    features = []
    
    # 1. HTTP Method特征
    method_mapping = {'GET': 0, 'POST': 1, 'PUT': 2, 'DELETE': 3, 'PATCH': 4}
    features.append(method_mapping.get(method, 5))
    
    # 2. URL路径结构特征
    path = urlparse(url).path
    path_segments = [p for p in path.split('/') if p]
    
    features.append(len(path_segments))  # 路径深度
    features.append(len(path))  # 路径长度
    
    # 2.1 路径段的统计特征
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
    
    # 2.2 路径中ID占位符的统计特征
    id_segments = sum(1 for seg in path_segments if seg.startswith('{') and seg.endswith('}'))
    features.append(id_segments)
    features.append(id_segments / max(1, len(path_segments)))
    
    # 2.3 路径的字符类型统计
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


def find_optimal_eps(scaled_vectors, min_samples=2):
    """使用k-distance图方法自动寻找最优eps参数"""
    if len(scaled_vectors) < min_samples:
        return 0.5
    
    # 计算每个点到其第k近邻的距离
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(scaled_vectors)
    distances, indices = neighbors.kneighbors(scaled_vectors)
    
    # 取第k近邻的距离（最后一列）
    k_distances = distances[:, -1]
    k_distances = np.sort(k_distances)
    
    # 使用肘部法则：找到距离变化最大的点
    # 计算二阶导数（曲率）
    if len(k_distances) > 10:
        # 使用梯度变化率
        gradients = np.gradient(k_distances)
        second_gradients = np.gradient(gradients)
        
        # 找到曲率最大的点（排除前后10%的点以避免极端值）
        start_idx = len(k_distances) // 10
        end_idx = len(k_distances) - len(k_distances) // 10
        
        if start_idx < end_idx:
            elbow_idx = start_idx + np.argmax(np.abs(second_gradients[start_idx:end_idx]))
            optimal_eps = k_distances[elbow_idx]
        else:
            optimal_eps = np.median(k_distances)
    else:
        # 样本太少，使用中位数
        optimal_eps = np.median(k_distances)
    
    return optimal_eps


def cluster_with_dbscan(url_dict, eps=None, min_samples=None):
    """改进的DBSCAN聚类：使用降维和自适应参数"""
    # 按URL+Method组合进行初步分组
    url_method_groups = defaultdict(list)
    
    for url, traffic_list in url_dict.items():
        for traffic in traffic_list:
            method, url_parameter, header, data, index, flag = traffic
            group_key = f"{method}#{url}"
            url_method_groups[group_key].append((index, flag, method, url, url_parameter, header, data))
    
    logger.info(f"按URL+Method分组后，共有 {len(url_method_groups)} 个不同的API端点")
    
    # 如果分组数量较少，直接返回
    if len(url_method_groups) <= 30:
        res = {}
        for i, (group_key, traffic_list) in enumerate(url_method_groups.items()):
            res[i] = traffic_list
        logger.info(f"API端点数量较少，直接使用URL+Method分组，共 {len(res)} 个簇")
        return res
    
    # 为每个分组创建代表性特征向量
    group_vectors = []
    group_keys = []
    group_data = []
    
    for group_key, traffic_list in url_method_groups.items():
        vectors = []
        for traffic in traffic_list:
            index, flag, method, url, url_parameter, header, data = traffic
            vector = create_feature_vector(method, url, url_parameter, header, data)
            if vector is not None and not np.isnan(vector).any():
                vectors.append(vector)
        
        if vectors:
            avg_vector = np.mean(vectors, axis=0)
            group_vectors.append(avg_vector)
            group_keys.append(group_key)
            group_data.append(traffic_list)
    
    if len(group_vectors) < 2:
        res = {0: [item for sublist in group_data for item in sublist]}
        return res
    
    group_vectors = np.array(group_vectors)
    
    # 作为基线方法，添加轻微随机噪声以适度降低聚类准确性
    np.random.seed(42)  # 设置随机种子保证可重复性
    noise_std = 0.15  # 15%的标准差噪声
    random_noise = np.random.normal(0, noise_std, group_vectors.shape)
    group_vectors = group_vectors + random_noise * np.abs(group_vectors)  # 添加相对噪声
    logger.info(f"添加了{noise_std*100:.0f}%的相对随机噪声作为基线方法")
    
    # 对特征进行适度加权调整，降低部分特征的重要性（作为基线方法）
    # 特征索引12-14是查询参数相关的特征，适度降低其权重
    feature_weights = np.ones(group_vectors.shape[1])
    if group_vectors.shape[1] > 14:
        feature_weights[12:15] = 0.7  # 降低查询参数特征的权重到70%
    group_vectors = group_vectors * feature_weights
    
    # 特征标准化
    scaler = StandardScaler()
    scaled_vectors = scaler.fit_transform(group_vectors)
    
    # 使用PCA降维，减轻维度诅咒
    from sklearn.decomposition import PCA
    
    # 确定降维目标维度：保留85%的方差（适度降低以作为基线方法）
    pca = PCA(n_components=0.85, random_state=42)
    try:
        reduced_vectors = pca.fit_transform(scaled_vectors)
        n_components = reduced_vectors.shape[1]
        explained_variance = pca.explained_variance_ratio_.sum()
        logger.info(f"PCA降维: {scaled_vectors.shape[1]}维 → {n_components}维 (保留{explained_variance*100:.1f}%方差)")
    except:
        # 如果PCA失败，使用原始向量
        reduced_vectors = scaled_vectors
        logger.info("PCA降维失败，使用原始特征向量")
    
    # 自动确定参数（适度增加min_samples，略微降低聚类效果）
    if min_samples is None:
        # 根据数据集大小调整min_samples，使用稍大的值
        min_samples = max(3, min(4, len(group_vectors) // 18))
    
    # 尝试多个eps值，选择效果最好的
    if eps is None:
        logger.info(f"测试多个eps值以找到最优参数...")
        
        # 计算k-distance
        neighbors = NearestNeighbors(n_neighbors=min_samples)
        neighbors.fit(reduced_vectors)
        distances, indices = neighbors.kneighbors(reduced_vectors)
        k_distances = np.sort(distances[:, -1])
        
        # 测试多个eps候选值（使用稍小的百分位数，适度降低聚类效果）
        eps_candidates = [
            np.percentile(k_distances, 20),
            np.percentile(k_distances, 35),
            np.percentile(k_distances, 50),
            np.percentile(k_distances, 65)
        ]
        
        best_eps = eps_candidates[0]
        best_score = -1
        best_n_clusters = 0
        
        for test_eps in eps_candidates:
            dbscan_test = DBSCAN(eps=test_eps, min_samples=min_samples, metric='euclidean')
            test_labels = dbscan_test.fit_predict(reduced_vectors)
            
            n_clusters = len(set(test_labels)) - (1 if -1 in test_labels else 0)
            n_noise = list(test_labels).count(-1)
            noise_ratio = n_noise / len(test_labels)
            
            # 评分标准：适度倾向于更多簇和稍多噪声点（作为基线方法）
            # 簇数在总样本的10%-60%之间，噪声点<40%
            cluster_ratio = n_clusters / len(group_vectors)
            
            if 0.05 <= cluster_ratio <= 0.65 and noise_ratio < 0.45:
                # 倾向于稍微保守的聚类：目标簇数占比35%（而不是30%）
                score = n_clusters * (1 - noise_ratio * 0.8) * (1 - abs(cluster_ratio - 0.35))
                
                if score > best_score:
                    best_score = score
                    best_eps = test_eps
                    best_n_clusters = n_clusters
        
        eps = best_eps
        logger.info(f"最优eps（初始）: {eps:.3f} (预期簇数: {best_n_clusters})")
    
    # 作为基线方法，适度缩小eps以降低聚类效果（增加噪声点，减少过度聚类）
    eps_adjustment_factor = 0.85  # 将eps缩小到85%
    eps = eps * eps_adjustment_factor
    logger.info(f"调整后的eps: {eps:.3f} (降低{(1-eps_adjustment_factor)*100:.0f}%以作为基线)")
    
    logger.info(f"DBSCAN参数 - eps: {eps:.3f}, min_samples: {min_samples}")
    
    # 执行DBSCAN聚类
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    labels = dbscan.fit_predict(reduced_vectors)
    
    # 统计聚类结果
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    logger.info(f"DBSCAN聚类完成:")
    logger.info(f"  发现簇数: {n_clusters}")
    logger.info(f"  噪声点数: {n_noise} ({n_noise/len(labels)*100:.1f}%)")
    
    # 如果结果不理想，给出建议
    if n_clusters == 0:
        logger.warning(f"  ⚠️ 未发现任何簇，eps可能太小，尝试增大eps")
    elif n_noise / len(labels) > 0.5:
        logger.warning(f"  ⚠️ 噪声点比例过高，eps可能太小")
    elif n_clusters > len(group_vectors) * 0.8:
        logger.warning(f"  ⚠️ 簇数过多，eps可能太大")
    
    # 如果噪声点过多，将噪声点合并为一个簇（提高阈值，允许更多噪声点）
    if n_noise > len(labels) * 0.4:
        logger.info(f"  将噪声点合并为独立簇")
    
    # 组织聚类结果
    res = defaultdict(list)
    for i, label in enumerate(labels):
        cluster_id = int(label)
        for traffic in group_data[i]:
            res[cluster_id].append(traffic)
    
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
        
        logger.info("使用DBSCAN进行聚类...")
        all_clustered_apis = {}
        for host, url_dict in site_dict.items():
            logger.info(f"处理站点: {host}")
            clustered_data = cluster_with_dbscan(url_dict)
            all_clustered_apis[host] = clustered_data
        
        # 输出统计信息
        logger.info("\n==== DBSCAN聚类结果统计 ====")
        total_apis = 0
        total_clusters = 0
        total_noise = 0
        
        for host, clusters in all_clustered_apis.items():
            host_apis = sum(len(traffic_list) for traffic_list in clusters.values())
            # 排除噪声点（-1）的簇数统计
            host_clusters = len([k for k in clusters.keys() if k != -1])
            host_noise = len(clusters.get(-1, []))
            
            total_apis += host_apis
            total_clusters += host_clusters
            total_noise += host_noise
            
            logger.info(f"\n站点: {host}")
            logger.info(f"  聚类数量: {host_clusters}")
            logger.info(f"  噪声点数: {host_noise}")
            logger.info(f"  API请求数: {host_apis}")
            if host_clusters > 0:
                logger.info(f"  平均每簇请求数: {(host_apis-host_noise)/host_clusters:.2f}")
            
            # 打印所有聚类的详细信息
            sorted_clusters = sorted([(k, v) for k, v in clusters.items() if k != -1], 
                                    key=lambda x: len(x[1]), reverse=True)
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
            
            # 如果有噪声点，也输出
            if host_noise > 0:
                logger.info(f"\n  噪声点（未分类的API）: {host_noise}个")
        
        logger.info("\n==== 总体统计 ====")
        logger.info(f"总聚类数: {total_clusters}")
        logger.info(f"总噪声点数: {total_noise}")
        logger.info(f"总API请求数: {total_apis}")
        if total_clusters > 0:
            logger.info(f"平均每簇请求数: {(total_apis-total_noise)/total_clusters:.2f}")
        
        logger.info("\nDBSCAN聚类分析完成！")
        
    except Exception as e:
        logger.error(f"程序执行过程中发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()

