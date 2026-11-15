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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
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
    # 如果一个键实际上有多个值，这里只会保留最后一个值。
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
            # 根据需要添加更多类型的处理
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
        # data_dict = eval(data)
        try:
            if data.strip().startswith("{'img"):
                return None
        except AttributeError:
            return None
        # 将Python的True/False转换为JSON的true/false，将None转换为null
        # 同时确保所有的字符串值用双引号包围
        data_as_json_string = json.dumps(eval(data))
        # 现在可以安全地使用json.loads来解析这个字符串
        data_dict = json.loads(data_as_json_string)
        return data_dict
    elif content_type == "text/xml":
        method_name, p = extract_xml_rpc_request_details(data)
        return (method_name, p)


def is_id_pattern(part, previous_part=None, previous_parts=None, learned_patterns=None):
    """
    判断URL路径部分是否符合ID模式，包括学习到的模式
    
    参数:
    - part: 要判断的路径部分
    - previous_part: 路径中的前一部分，用于上下文判断
    - previous_parts: 完整的前面路径部分，用于更复杂的上下文判断
    - learned_patterns: 从数据集学习到的模式
    
    返回:
    - (bool, str): (是否是ID, ID类型)
    """
    # 0. 排除非ID的常见路径部分
    non_id_parts = {
        # API版本号
        'v1', 'v2', 'v3', 'v4', 'v5', 'api',
        # 标准资源和操作名
        'users', 'admin', 'auth', 'login', 'logout', 'register',
        'products', 'orders', 'items', 'resources', 'docs', 'swagger',
        'status', 'health', 'ping', 'info', 'metrics', 'stats',
        # 动作/动词
        'get', 'list', 'create', 'update', 'delete', 'edit', 'view', 'add', 'remove'
    }
    
    # 快速检查：如果路径部分是已知的非ID部分，直接返回False
    if part.lower() in non_id_parts:
        return False, None
        
    # 如果路径部分是常见的版本标识格式(如v1, api-v2)，也直接返回False
    if re.match(r'^(api-)?v\d+$', part, re.IGNORECASE):
        return False, None
    
    # 特殊检查：用户名路径
    # 检查是否是"user/name"后面的部分
    if previous_parts and len(previous_parts) >= 2:
        if previous_parts[-2:] == ['user', 'name'] and re.match(r'^user[A-Z]$', part):
            return True, "username"
        
        if previous_parts[-2:] == ['user', 'name']:
            return True, "username"
            
    # 1. 检查学习到的模式
    if learned_patterns:
        for pattern, id_type in learned_patterns.items():
            if re.match(pattern, part):
                return True, id_type
    
    # 2. 已知特定格式的ID模式
    known_patterns = {
        r'^tid\d+$': 'teacher_id',          # tid + 数字 (tid00, tid01...)
        r'^USN\d+$': 'student_id',          # USN + 数字 (USN21, USN13...)
        r'^user\d+$': 'user_id',            # user + 数字
        r'^item\d+$': 'item_id',            # item + 数字
        r'^order\d+$': 'order_id',          # order + 数字
        r'^cust\d+$': 'customer_id',        # cust + 数字
        r'^prod\d+$': 'product_id',         # prod + 数字
        r'^(id|ID)\d+$': 'general_id',      # id + 数字
    }
    
    # 检查是否匹配已知模式
    for pattern, id_type in known_patterns.items():
        if re.match(pattern, part):
            return True, id_type
    
    # 3. UUID格式
    if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', part):
        return True, 'uuid'
    
    # 3.1 简短UUID格式（如suTVK3RWUfiugDi5）
    # 检查是否为16位的字母数字组合，这通常是短UUID格式
    if re.match(r'^[a-zA-Z0-9]{16}$', part) and any(c.isalpha() for c in part) and any(c.isdigit() for c in part):
        return True, 'short_uuid'
        
    # 4. 基于上下文识别数字ID
    if part.isdigit():
        # 常见的ID上下文列表
        id_contexts = {
            'user': 'user_id',
            'customer': 'customer_id',
            'order': 'order_id',
            'product': 'product_id',
            'item': 'item_id',
            'resource': 'resource_id',
            'memo': 'memo_id',
            'teacher': 'teacher_id',
            'student': 'student_id',
            'class': 'class_id',
            'course': 'course_id',
            'id': 'general_id'
        }
        
        if previous_part and previous_part.lower() in id_contexts:
            return True, id_contexts[previous_part.lower()]
        return True, 'numeric_id'  # 无上下文时的默认ID类型
    
    # 5. 常见字母数字混合ID格式
    # 例如: abc123, xyz-789, id_456
    match = re.match(r'^[a-zA-Z]+[\-_]?\d+$', part)
    if match:
        # 提取字母前缀
        prefix_match = re.match(r'^([a-zA-Z]+)', part)
        if prefix_match is not None:
            prefix = prefix_match.group(1).lower()
        else:
            prefix = ""
        
        # 已知前缀映射
        prefix_mapping = {
            'user': 'user_id',
            'usr': 'user_id',
            'cust': 'customer_id',
            'prod': 'product_id',
            'item': 'item_id',
            'ord': 'order_id',
            'id': 'general_id'
        }
        
        # 排除常见的版本号前缀
        if prefix in ['v', 'api']:
            return False, None
            
        id_type = prefix_mapping.get(prefix, f"{prefix}_id")
        return True, id_type
    
    # 6. 不是ID
    return False, None


def extract_key_value(df):
    """提取API关键信息，并规范化URL"""
    # 首先收集所有URL路径进行分析
    all_url_paths = []
    for _, row in df.iterrows():
        url = row.values[1]
        if url and isinstance(url, str):
            parsed_url = cached_urlparse(url)
            all_url_paths.append(parsed_url.path)
    
    # 分析URL路径，自动学习ID模式
    known_ids, learned_patterns = analyze_id_patterns(all_url_paths)
    logger.info(f"自动学习到以下ID模式:")
    for id_type, data in known_ids.items():
        logger.info(f"  - {id_type}: {data['pattern']} (例如: {', '.join(data['examples'][:3])})")
    
    site_dict = defaultdict(lambda: defaultdict(list))  # 按站点分类存储API
    index = 0
    for _, row in df.iterrows():
        row = row.values

        method, url, header, data = row[0], row[1], row[2], row[3]

        # 检查URL是否为有效的字符串，过滤NaN值
        if not url or not isinstance(url, str) or pd.isna(url):
            continue
            
        # 过滤掉根路径
        try:
            parsed_url = cached_urlparse(url)
        except Exception as e:
            logger.warning(f"警告: 无法解析URL '{url}': {e}")
            continue
            
        if parsed_url.path == '/':
            continue
            
        # 不再过滤登录页面，我们需要保留它们
        # 但仍然过滤static和index.php
        if 'index.php' in url.lower():
            continue

        # 增强的静态资源过滤
        # 1. 检查URL路径是否以静态资源扩展名结尾
        static_extensions = (
            '.js', '.css', '.png', '.jpg', '.jpeg', '.gif', '.ico', '.svg', '.woff', '.woff2', 
            '.ttf', '.eot', '.webp', '.xml', '.rss', '.bmp', '.tif', '.tiff', '.pdf', '.doc', 
            '.docx', '.xls', '.xlsx', '.ppt', '.pptx', '.zip', '.rar', '.7z', '.tar', '.gz', 
            '.mp3', '.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv'
        )
        if url.endswith(static_extensions) or 'rss.xml' in url.lower():
            continue
            
        # 2. 检查URL路径中是否包含典型的静态资源路径模式
        static_path_patterns = (
            '/assets/', '/static/', '/images/', '/img/', '/icons/', '/logo/', '/_assets/',
            '/css/', '/js/', '/fonts/', '/media/', '/videos/', '/audio/', '/docs/', '/files/',
            '/public/', '/resources/', '/content/', '/themes/', '/skins/', '/templates/',
            '/avatars/', '/thumbnails/', '/banners/', '/icons/', '/favicons/', '/packages/'
        )
        path_lower = parsed_url.path.lower()
        
        # 更严格的静态资源检查
        if any(pattern in path_lower for pattern in static_path_patterns):
            # 如果路径包含静态资源模式，进一步检查是否为静态资源
            if url.endswith(static_extensions) or re.search(
                r'\.(svg|png|jpg|jpeg|gif|ico|webp|css|js|woff|woff2|ttf|eot|bmp|tif|tiff|pdf|'
                r'doc|docx|xls|xlsx|ppt|pptx|zip|rar|7z|tar|gz|mp3|mp4|avi|mov|wmv|flv|mkv)$', 
                url, re.IGNORECASE
            ):
                continue
                
        # 3. 特殊处理：针对您提到的特定SVG文件模式
        # 检查是否包含典型的CDN或云存储中的静态资源模式
        special_static_patterns = (
            'cloudflarestorage.com', 's3.amazonaws.com', 'azureedge.net', 
            'googleapis.com', 'gstatic.com', 'cloudfront.net'
        )
        if any(pattern in url.lower() for pattern in special_static_patterns):
            # 如果是CDN或云存储URL且包含_assets或assets路径，很可能是静态资源
            if ('_assets' in path_lower or 'assets' in path_lower) and url.endswith('.svg'):
                continue
            # 增强过滤：如果URL包含典型的图标或logo模式，也过滤掉
            icon_logo_patterns = ['icon', 'logo', 'avatar', 'image', 'favicon', 'symbol', 'badge', 'button']
            if any(icon_pattern in url.lower() for icon_pattern in icon_logo_patterns):
                continue

        # 4. 增强过滤：检查URL是否包含典型的静态资源关键词
        static_resource_keywords = [
            'icon', 'logo', 'avatar', 'image', 'favicon', 'symbol', 'badge', 'button',
            'font', 'css', 'js', 'script', 'style', 'theme', 'skin', 'template',
            'package', 'lib', 'library', 'vendor', 'thirdparty'
        ]
        if any(keyword in url.lower() for keyword in static_resource_keywords):
            # 如果URL包含静态资源关键词且以静态资源扩展名结尾，则过滤掉
            if url.endswith(static_extensions):
                continue
            # 特殊处理：即使没有扩展名，如果路径以典型的静态资源结尾也过滤掉
            path_lower = parsed_url.path.lower()
            if any(path_lower.endswith('/' + keyword) for keyword in ['icon', 'logo', 'avatar', 'image', 'favicon']):
                continue
                
        # 5. 检查Content-Type是否为静态资源类型或HTML页面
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
            
            # 如果没有Content-Type字段，直接判定为非API端点
            if not has_content_type:
                continue
                
            # 排除常见的静态资源Content-Type和HTML页面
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
            # 如果没有header或者header不是字符串，直接判定为非API端点
            continue

        # 规范化URL：替换所有UUID和数字ID为通用路径
        path_parts = parsed_url.path.split('/')
        normalized_path_parts = []
        
        # 保存所有非空路径部分，用于上下文识别
        non_empty_parts = [p for p in path_parts if p]
        
        # 遍历路径部分，识别并替换ID
        for i, part in enumerate(path_parts):
            # 跳过空部分
            if not part:
                normalized_path_parts.append(part)
                continue
                
            # 获取前一个路径部分（如果存在）
            previous_part = path_parts[i-1] if i > 0 else None
            
            # 获取当前位置前面的所有非空路径部分，用于上下文判断
            current_idx = non_empty_parts.index(part) if part in non_empty_parts else -1
            previous_parts = non_empty_parts[:current_idx] if current_idx > 0 else []
            
            # 检查是否是ID模式，使用学习到的模式
            is_id, id_type = is_id_pattern(part, previous_part, previous_parts, learned_patterns)
            
            if is_id:
                normalized_path_parts.append(f"{{{id_type}}}")
            else:
                normalized_path_parts.append(part)
        
        # 重建路径
        normalized_path = '/'.join(normalized_path_parts)
        if not normalized_path.startswith('/'):
            normalized_path = '/' + normalized_path
            
        # 移除末尾的斜杠，除非是根路径
        if normalized_path != '/' and normalized_path.endswith('/'):
            normalized_path = normalized_path[:-1]
            
        # 构建规范化URL
        normalized_url = parsed_url._replace(path=normalized_path, query='').geturl()
        
        url_parameter = extract_query_params(url)
        
        # 标准化URL参数中的用户名
        if 'creatorUsername' in url_parameter:
            url_parameter['creatorUsername'] = '{username}'
            
        url = normalized_url

        # 提取主机名
        host = parsed_url.netloc  # 例如：47.97.114.24:5230

        flag = True
        if index >= 2442:
            flag = False
        site_dict[host][url].append((method, url_parameter, header, data, index, flag))
        index += 1
    return site_dict


def create_feature_vector(method, url, url_parameter, header, data):
    """创建通用的特征向量用于KMeans聚类"""
    features = []
    
    # 1. HTTP Method特征
    method_mapping = {'GET': 0, 'POST': 1, 'PUT': 2, 'DELETE': 3, 'PATCH': 4}
    features.append(method_mapping.get(method, 5))
    
    # 2. URL路径结构特征
    path = urlparse(url).path
    path_segments = [p for p in path.split('/') if p]
    
    features.append(len(path_segments))  # 路径深度
    features.append(len(path))  # 路径长度
    
    # 2.1 路径段的统计特征（通用）
    if path_segments:
        avg_segment_length = sum(len(seg) for seg in path_segments) / len(path_segments)
        max_segment_length = max(len(seg) for seg in path_segments)
        min_segment_length = min(len(seg) for seg in path_segments)
    else:
        avg_segment_length = 0
        max_segment_length = 0
        min_segment_length = 0
    
    features.append(avg_segment_length)  # 平均段长度
    features.append(max_segment_length)  # 最大段长度
    features.append(min_segment_length)  # 最小段长度
    
    # 2.2 路径中ID占位符的统计特征（通用）
    # 统计包含"{...}"格式的段数量
    id_segments = sum(1 for seg in path_segments if seg.startswith('{') and seg.endswith('}'))
    features.append(id_segments)  # ID占位符数量
    features.append(id_segments / max(1, len(path_segments)))  # ID占位符比例
    
    # 2.3 路径的字符类型统计（通用）
    alpha_count = sum(1 for c in path if c.isalpha())
    digit_count = sum(1 for c in path if c.isdigit())
    special_count = sum(1 for c in path if c in '/_-.')
    
    features.append(alpha_count / max(1, len(path)))  # 字母比例
    features.append(digit_count / max(1, len(path)))  # 数字比例
    features.append(special_count / max(1, len(path)))  # 特殊字符比例
    
    # 3. 查询参数特征
    features.append(len(url_parameter))  # 参数数量
    
    if url_parameter:
        param_lengths = [len(str(v)) for v in url_parameter.values()]
        param_key_lengths = [len(str(k)) for k in url_parameter.keys()]
        
        features.append(sum(param_lengths) / len(param_lengths))  # 参数值平均长度
        features.append(max(param_lengths))  # 参数值最大长度
        features.append(sum(param_key_lengths) / len(param_key_lengths))  # 参数名平均长度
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
    
    # 4.1 Content-Type特征（不区分大小写）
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
    
    # 4.2 Header数量
    features.append(len(header_dict))
    
    # 4.3 是否有认证相关的Header（通用检测）
    auth_keywords = ['authorization', 'auth', 'token', 'key', 'bearer']
    auth_present = any(any(keyword in k.lower() for keyword in auth_keywords) 
                      for k in header_dict.keys())
    features.append(1 if auth_present else 0)
    
    # 5. 请求体特征
    if data:
        if isinstance(data, dict):
            features.append(len(data))  # 字段数量
            
            if data:
                value_lengths = [len(str(v)) for v in data.values()]
                key_lengths = [len(str(k)) for k in data.keys()]
                
                features.append(sum(value_lengths) / len(value_lengths))  # 值平均长度
                features.append(sum(key_lengths) / len(key_lengths))  # 键平均长度
                
                # 请求体结构复杂度
                complexity = sum(1 for v in data.values() if isinstance(v, (dict, list)))
                features.append(complexity)  # 嵌套对象数量
                features.append(complexity / len(data))  # 复杂度比例
            else:
                features.extend([0, 0, 0, 0])
        else:
            # 非字典类型的数据
            data_length = len(str(data))
            features.append(1)  # 视为一个字段
            features.append(data_length)
            features.append(data_length)
            features.append(0)
            features.append(0)
    else:
        features.extend([0, 0, 0, 0, 0])
    
    return np.array(features, dtype=np.float32)


def cluster_with_kmeans(url_dict, n_clusters=None):
    """改进的聚类策略：先按URL+Method分组，避免同一API被拆分"""
    # 按URL+Method组合进行初步分组
    url_method_groups = defaultdict(list)
    
    for url, traffic_list in url_dict.items():
        for traffic in traffic_list:
            method, url_parameter, header, data, index, flag = traffic
            # 使用URL+Method作为分组键
            group_key = f"{method}#{url}"
            url_method_groups[group_key].append((index, flag, method, url, url_parameter, header, data))
    
    logger.info(f"按URL+Method分组后，共有 {len(url_method_groups)} 个不同的API端点")
    
    # 如果分组数量较少，直接返回这些分组
    if len(url_method_groups) <= 50:
        # 直接使用URL+Method分组作为聚类结果
        res = {}
        for i, (group_key, traffic_list) in enumerate(url_method_groups.items()):
            res[i] = traffic_list
        logger.info(f"API端点数量适中，直接使用URL+Method分组，共 {len(res)} 个簇")
        return res
    
    # 如果分组过多，使用KMeans进一步合并相似的API
    logger.info(f"API端点数量较多，使用KMeans进一步聚类...")
    
    # 为每个分组创建一个代表性特征向量（使用该组的平均特征）
    group_vectors = []
    group_keys = []
    group_data = []
    
    for group_key, traffic_list in url_method_groups.items():
        # 计算该组的平均特征向量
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
        # 向量太少，直接返回
        res = {0: [item for sublist in group_data for item in sublist]}
        return res
    
    group_vectors = np.array(group_vectors)
    
    # 特征标准化
    scaler = StandardScaler()
    scaled_vectors = scaler.fit_transform(group_vectors)
    
    # 确定聚类数量（聚类数应该远小于分组数）
    if n_clusters is None:
        # 使用较少的聚类数，确保合并效果
        n_clusters = max(min(int(len(group_vectors) * 0.3), 30), 2)
    
    n_clusters = min(n_clusters, len(group_vectors))
    
    logger.info(f"对 {len(group_vectors)} 个API端点进行KMeans聚类，目标聚类数: {n_clusters}")
    
    # 执行KMeans聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(scaled_vectors)
    
    # 计算并输出评估指标
    if len(set(labels)) > 1:
        from sklearn.metrics import silhouette_score
        sil_score = silhouette_score(scaled_vectors, labels)
        logger.info(f"聚类质量评估 - 轮廓系数: {sil_score:.3f}")
    
    # 组织聚类结果：同一个KMeans簇中的所有URL+Method组合的流量合并
    res = defaultdict(list)
    for i, label in enumerate(labels):
        for traffic in group_data[i]:
            res[int(label)].append(traffic)
    
    return dict(res)


def analyze_id_patterns(url_paths):
    """
    分析URL路径集合以自动发现ID模式
    
    参数:
    - url_paths: URL路径列表
    
    返回:
    - 包含发现的ID模式的字典
    """
    # 分割所有路径并收集路径部分
    all_path_parts = []
    for url_path in url_paths:
        parts = [p for p in url_path.split('/') if p]
        all_path_parts.extend(parts)
    
    # 统计每个部分出现的频率
    part_counter = {}
    for part in all_path_parts:
        if part not in part_counter:
            part_counter[part] = 0
        part_counter[part] += 1
    
    # 分析可能的ID格式
    potential_patterns = {}
    known_ids = {}
    
    # 排除非ID的常见路径部分（API版本号、资源类型等）
    non_id_parts = {
        # API版本号
        'v1', 'v2', 'v3', 'v4', 'v5', 'api',
        # 标准资源和操作名
        'users', 'admin', 'auth', 'login', 'logout', 'register',
        'products', 'orders', 'items', 'resources', 'docs', 'swagger',
        'status', 'health', 'ping', 'info', 'metrics', 'stats',
        # 动作/动词
        'get', 'list', 'create', 'update', 'delete', 'edit', 'view', 'add', 'remove'
    }
    
    # 预定义的ID格式正则表达式模式
    id_patterns = [
        (r'^\d+$', 'numeric_id'),                     # 纯数字
        (r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', 'uuid'),  # UUID
        (r'^[a-zA-Z]+\d+$', 'prefixed_id'),           # 字母前缀+数字(如tid00)
        (r'^[a-zA-Z]+[\-_\.]\d+$', 'separated_id'),   # 字母前缀-数字(如user-123)
        (r'^[A-Za-z0-9]{6,}$', 'alphanumeric_id')     # 字母数字混合(长度>=6)
    ]
    
    # 提取每个部分的前缀模式
    prefix_counter = {}
    for part in all_path_parts:
        # 跳过常见的非ID部分
        if part.lower() in non_id_parts:
            continue
            
        # 跳过版本号格式
        if re.match(r'^(api-)?v\d+$', part, re.IGNORECASE):
            continue
            
        for pattern, type_name in id_patterns:
            if re.match(pattern, part):
                # 对于前缀ID提取前缀
                if type_name == 'prefixed_id':
                    prefix_match = re.match(r'^([a-zA-Z]+)', part)
                    if prefix_match is not None:
                        prefix = prefix_match.group(1).lower()
                    else:
                        prefix = ""
                    
                    # 跳过常见的版本号前缀
                    if prefix in ['v', 'api']:
                        continue
                        
                    if prefix not in prefix_counter:
                        prefix_counter[prefix] = {"count": 0, "examples": []}
                    prefix_counter[prefix]["count"] += 1
                    if len(prefix_counter[prefix]["examples"]) < 5:  # 保留最多5个示例
                        prefix_counter[prefix]["examples"].append(part)
    
    # 识别常见的ID前缀
    common_prefixes = []
    for prefix, data in prefix_counter.items():
        if data["count"] >= 3:  # 至少出现3次才算常见前缀
            # 在未来的ID识别中使用这个前缀
            pattern = f'^{prefix}\\d+$'
            id_type = f"{prefix}_id"
            potential_patterns[pattern] = id_type
            known_ids[id_type] = {"pattern": pattern, "examples": data["examples"]}
            common_prefixes.append(prefix)
    
    # 返回潜在ID模式
    return known_ids, potential_patterns


def main():
    """主函数，执行API资产发现流程"""
    try:
        # 使用相对路径，避免中文路径编码问题
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        excel_file = os.path.join(current_dir, "Humhub1.xlsx")
        
        # 检查文件是否存在
        if not os.path.exists(excel_file):
            logger.error(f"Excel文件不存在: {excel_file}")
            return
            
        logger.info(f"正在读取Excel文件: {excel_file}")
        df = pd.read_excel(excel_file)
        logger.info(f"成功读取 {len(df)} 行数据")

        # 提取API基本信息
        logger.info("开始提取API基本信息...")
        site_dict = extract_key_value(df)
        
        # 对每个站点的API进行KMeans聚类
        logger.info("使用KMeans进行聚类...")
        all_clustered_apis = {}
        for host, url_dict in site_dict.items():
            logger.info(f"处理站点: {host}")
            clustered_data = cluster_with_kmeans(url_dict)
            all_clustered_apis[host] = clustered_data
        
        # 输出统计信息
        logger.info("\n==== KMeans聚类结果统计 ====")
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
                    # 统计HTTP方法分布
                    method_count = defaultdict(int)
                    urls = []
                    for traffic in traffic_list:
                        index, flag, method, url, url_parameter, header, data = traffic
                        method_count[method] += 1
                        urls.append(url)
                    
                    # 获取主路径（出现最频繁的URL）
                    url_counter = defaultdict(int)
                    for url in urls:
                        url_counter[url] += 1
                    primary_url = max(url_counter.items(), key=lambda x: x[1])[0]
                    
                    # 格式化HTTP方法分布
                    method_dist = ", ".join([f"{method}({count})" for method, count in sorted(method_count.items())])
                    
                    logger.info(f"    聚类 {cluster_id} (共{len(traffic_list)}个请求):")
                    logger.info(f"      主路径: {primary_url}")
                    logger.info(f"      HTTP方法分布: {method_dist}")
        
        logger.info("\n==== 总体统计 ====")
        logger.info(f"总聚类数: {total_clusters}")
        logger.info(f"总API请求数: {total_apis}")
        if total_clusters > 0:
            logger.info(f"平均每簇请求数: {total_apis/total_clusters:.2f}")
        
        logger.info("\nKMeans聚类分析完成！")
        
    except Exception as e:
        logger.error(f"程序执行过程中发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()

