import datetime
import re
import uuid
from collections import Counter
import base64
import pandas as pd
import wordninja
from http.cookies import SimpleCookie
import json
from urllib.parse import parse_qsl
import warnings
from xml.etree import ElementTree

import os

from IVD_HTTP.api_util import API, load_customized_apis

PROJ_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore", category=DeprecationWarning)

API_RULES = None


# 将URL解码为URL主体和请求参数字典
def url_tokenizer(url):
    tr = re.split(r'[\/\?\&#]', url)
    d = {}
    ttr = []
    for i in range(len(tr)):
        if i <= 2: continue
        t = tr[i]
        if '=' in t:
            t = t.split('=')
            d[t[0]] = t[1]
        else:
            ttr.append(t)
    result = ttr
    return result, d


# 判断字符串是否是合法的UUID
def is_valid_uuid(input_str):
    try:
        uuid_obj = uuid.UUID(input_str)
        return str(uuid_obj) == input_str  # 确保输入的字符串与UUID格式相匹配
    except:
        return False


# 判断key中是不是有“id”字符串
def match_id(key):
    key = key.lower()
    key = wordninja.split(key)
    for k in key:
        if k == "id":
            return True


def match_name(key):
    key = key.lower()
    key = wordninja.split(key)
    for k in key:
        if k == "name":
            return True


# 将cookie转换为字典
def parse_cookie(cookie_str):
    cookie = SimpleCookie()
    cookie.load(cookie_str)

    cookie_dict = {}
    for key, morsel in cookie.items():
        cookie_dict[key] = morsel.value

    return cookie_dict


# 检测URL和请求体中的id，返回id列表和id所在位置
def id_detection(url, data):
    url_body, query_dict = url_tokenizer(url)
    id_list = []
    location_list = {'url': [], 'query': [], 'data': []}
    for i in range(len(url_body)):
        b = url_body[i]
        if is_valid_uuid(b) or b.isdigit():
            id_list.append(b)
            location_list['url'].append(i)
    for k in query_dict.keys():
        b = query_dict[k]
        if (is_valid_uuid(b) or b.isdigit()) and match_id(b):
            id_list.append(b)
            location_list['query'].append(k)
        elif match_name(k):
            id_list.append(b)
            location_list['query'].append(k)
    if not isinstance(data, dict):
        return id_list, location_list
    for a in data.keys():
        b = data[a]
        if match_id(a) or is_valid_uuid(b):
            id_list.append(b)
            location_list["data"].append(a)
        elif match_name(a):
            id_list.append(b)
            location_list["data"].append(a)
    return id_list, location_list


# base64解码
def base64_url_decode(inp):
    padding_factor = (4 - len(inp) % 4) % 4
    inp += "=" * padding_factor
    return base64.urlsafe_b64decode(inp)


def parse_data(content_type, data):
    if content_type == 'application/x-www-form-urlencoded':
        return dict(parse_qsl(data))
    elif content_type == 'application/json':
        return eval(data)
    elif content_type == 'text/xml':
        root = ElementTree.fromstring(data)
        return {child.tag: child.text for child in root}
    elif content_type == 'multipart/form-data':
        return parse_multipart_data(data)
    else:
        raise ValueError("Unsupported content type")


def parse_multipart_data(data):
    # 假设data包含boundary作为首部
    boundary = re.search(r'boundary=(.*)', data).group(1)
    parts = data.split('--' + boundary)
    result = []
    for part in parts:
        if part and part != '--':
            headers_body = part.split('\r\n\r\n', 1)
            headers_raw = headers_body[0].strip()
            headers = parse_multipart_headers(headers_raw)
            body = headers_body[1].strip() if len(headers_body) > 1 else None
            part_dict = headers
            if body:
                part_dict['body'] = body
            result.append(part_dict)
    return result


def parse_multipart_headers(headers_raw):
    headers = {}
    for header in headers_raw.split('\r\n'):
        key, value = header.split(':', 1)
        headers[key.strip()] = value.strip()
    return headers


# 资源提取
def get_endpoint_and_user_for_API_flow_data(API_flow_data, user_key, mode='h'):
    Method = API_flow_data[1]
    URL = API_flow_data[2]
    try:
        header = eval(API_flow_data[3])
    except Exception:
        header = {}
    header_lower = {key.lower(): value for key, value in header.items()}
    data = API_flow_data[4]
    ress = Method + "!"
    if mode == 'h':
        url_body, query = url_tokenizer(URL)
        try:
            contentType = header_lower["content-type"]
            data = parse_data(contentType, data)
        except:
            pass
        _, location = id_detection(URL, data)
        URL = '/'.join(url_body)
        if len(query) != 0:
            query_new = {key: value for key, value in query.items() if key in location['query']}
            URL += "?"
            URL += "&".join([f"{key}={value}" for key, value in query_new.items()])
        if Method == "Post" and len(data) != 0:
            new_data = {key: value for key, value in data.items() if key in location['data']}
            URL += f"!{new_data}"
        ress += URL
    elif mode == 'v':
        url_body, query = url_tokenizer(URL)
        _, location = id_detection(URL, data)
        url_new_body = [url_body[i] for i in range(len(url_body)) if i not in location['url']]
        URL = "/".join(url_new_body)
        ress += URL
    type = API_flow_data[5]
    if user_key in header:
        uu = decode_jwt(header[user_key])
        if uu:
            return ress, uu, type
        return ress, header[user_key], type
    userr = "none"
    if "cookie" in header_lower:
        cookie = header_lower["cookie"]
        cookie_dict = parse_cookie(cookie)
        if user_key in cookie_dict:
            uu = decode_jwt(cookie_dict[user_key])
            if uu:
                return ress, uu, type
            userr = cookie_dict[user_key]
    return ress, userr, type


# token解码
def decode_jwt(token):
    try:
        parts = token.split('.')
        if len(parts) != 3:
            return False

        payload = json.loads(base64_url_decode(parts[1]).decode('utf-8'))

        possible_keys = ['sub', 'user_id', 'userid', 'username', 'email', 'id']
        user_info = {key: payload[key] for key in possible_keys if key in payload}

        if not user_info:
            return False

        for key in ['user_id', 'userid', 'sub', 'username', 'email', 'id']:
            if key in user_info:
                return user_info[key]

        return False
    except Exception as e:
        return False


# 功能级规则挖掘
def functional_based_rule_extract(train_df, user_key):
    endpoint_list = []
    endpoint_user_data = []
    for index, row in train_df.iterrows():
        row = row.values
        endpoint, user, _ = get_endpoint_and_user_for_API_flow_data(row, user_key, mode='v')

        if (endpoint not in endpoint_list) and (user is not None):
            endpoint_list.append(endpoint)
            endpoint_user_data.append([user])
        elif user is not None:
            endpoint_index = endpoint_list.index(endpoint)
            endpoint_user_data[endpoint_index].append(user)

    # print(endpoint_list)
    for i in range(len(endpoint_user_data)):
        epu = endpoint_user_data[i]
        ep = endpoint_list[i]

        result = Counter(epu)
        total_value = len(epu)
        threshold = total_value * 0.01
        if "admin" in ep:
            threshold = total_value * 0.05
        new_result = {}
        for key, value in result.items():
            if value >= threshold:
                # 去除值小于阈值的项
                new_result[key] = value
        endpoint_user_data[i] = list(new_result.keys())
    rule_dict = dict(zip(endpoint_list, endpoint_user_data))
    return rule_dict


#  对象级规则挖掘
def object_based_rule_extract(train_df, user_key):
    endpoint_list = []
    endpoint_user_data = []
    for index, row in train_df.iterrows():
        row = row.values
        endpoint, user, _ = get_endpoint_and_user_for_API_flow_data(row, user_key)
        if (endpoint not in endpoint_list) and (user is not None):
            endpoint_list.append(endpoint)
            endpoint_user_data.append([user])
        elif user is not None:
            endpoint_index = endpoint_list.index(endpoint)
            endpoint_user_data[endpoint_index].append(user)

    # print(endpoint_list)
    for i in range(len(endpoint_user_data)):
        epu = endpoint_user_data[i]
        result = Counter(epu)
        total_value = len(epu)
        # 设置阈值，这里假设阈值为总值的 5%
        threshold = total_value * 0.05
        new_result = {}
        for key, value in result.items():
            if value >= threshold:
                # 去除值小于阈值的项
                new_result[key] = value
        endpoint_user_data[i] = list(new_result.keys())
    rule_dict = dict(zip(endpoint_list, endpoint_user_data))
    return rule_dict


# 规则验证
def val(target_request, user_key, rule_dict, mode='h'):
    requests_list = target_request.values
    delete_epi = []
    for rq in requests_list:
        endpoint, user, type = get_endpoint_and_user_for_API_flow_data(rq, user_key, mode=mode)
        if endpoint not in rule_dict:
            continue
        if endpoint not in delete_epi and user not in rule_dict[endpoint] and type == 0:
            del rule_dict[endpoint]
    return rule_dict


# 异常流量识别
def anomaly_identify(target_request, user_key, rule_dict, mode='h', bad_list=None, new_user_pass=False):
    user_set = set()
    for rs, users in rule_dict.items():
        user_set.update(users)

    requests_list = target_request.values
    bad = {}
    for i in range(len(requests_list)):
        rq = requests_list[i]
        endpoint, user, type = get_endpoint_and_user_for_API_flow_data(rq, user_key, mode=mode)
        if endpoint not in rule_dict:
            continue
        if mode == 'h' and bad_list is not None and i in bad_list:
            continue
        if new_user_pass and user not in user_set:
            continue
        if user not in rule_dict[endpoint]:
            bad[i] = endpoint
    return bad


# # 解析 as_string 为字典
# def parse_and_replace(row):
#     try:
#         parsed_dict = eval(row)['as_string']
#         return parsed_dict
#     except:
#         pass


# # 读取College-ERP数据
# def read_college_data():
#     replacement_rules = {
#         'POST': 'Post',
#         'GET': 'Get',
#         'DELETE': 'Delete',
#         'PUT': 'Put'
#     }
#     df_train = pd.read_csv("../data/collegeERP_train.csv")
#     df_train['data'] = df_train['data'].apply(lambda x: parse_and_replace(x))
#     df_train['method'] = df_train['method'].replace(replacement_rules)
#     df_val = pd.read_csv("../data/collegeERP_val.csv")
#     df_val['data'] = df_val['data'].apply(lambda x: parse_and_replace(x))
#     df_val['method'] = df_val['method'].replace(replacement_rules)
#     df_test = pd.read_csv("../data/collegeERP_test.csv")
#     df_test['data'] = df_test['data'].apply(lambda x: parse_and_replace(x))
#     df_test['method'] = df_test['method'].replace(replacement_rules)
#     return df_train, df_val, df_test
#
#
# # 读取local_test数据
# def read_local_test_data():
#     df_train = pd.read_csv("../data/otherproj/generate_test_train.csv")
#     df_val = pd.read_csv("../data/otherproj/generate_test_validate.csv")
#     df_test = pd.read_csv("../data/otherproj/generate_test_test.csv")
#     return df_train, df_val, df_test
#
#
# # 读取train-ticket数据
# def read_train_ticket_data():
#     df_train = pd.read_csv("../data/train_ticket_train.csv")
#     df_val = pd.read_csv("../data/train_ticket_val.csv")
#     df_test = pd.read_csv("../data/train_ticket_test.csv")
#     return df_train, df_val, df_test

def read_data(train_path, val_path, test_path):
    """
    读取目标应用的训练/验证/测试集为DataFrame
    :param train_path, val_path, test_path: 训练/验证/测试集路径(csv文件)
    """
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    return df_train, df_val, df_test


def mining_and_save_rules(ukey, rule_path, train_path, val_path, test_path, api_config_path):
    """
    从训练集和验证集中挖掘关联规则并保存
    :param ukey: 用户授权字段名称
    :param rule_path: 关联规则保存路径(JSON文件)
    :param train_path, val_path, test_path: 训练/验证/测试集路径(csv文件)
    :param api_config_path: 待测API配置文件路径(yaml文件)
    """
    df_train, df_val, _ = read_data(train_path, val_path, test_path)
    apis, rules = mining_rules_foreach_apis(ukey, df_train, df_val, api_config_path)
    api_rules = []
    for i in range(len(apis)):
        api_rules.append({
            **apis[i].__dict__,
            **{'rules': {'rule_dict': rules[i][0], 'rule_dict_v': rules[i][1]}},
        })
    with open(rule_path, 'w') as f:
        json.dump(api_rules, f, indent=4)


def anomaly_identify_foreach_traffic_data(user_data, ukey, rule_path):
    """
    对于某个用户的流量数据，利用已保存的关联规则，依次检测每条流量是否为越权异常
    对于未出现在所有关联规则中的用户（新用户），认为此用户的流量均为正常流量
    :param user_data: 用户的流量数据DataFrame,格式与训练/验证/测试集的格式相同
    :param ukey: 用户授权字段名称
    :param rule_path: 关联规则保存路径(JSON文件)
    :return: 检测结果列表，表中每一项为对user_data中每一行的检测结果
        若为1则表示此条流量检测为越权异常；若为0则表示此条流量检测为正常；
        若为-1则表示此条流量对应的API不在"待测API配置文件"中，或者训练集中缺少足量的关于此API的流量以建立关联规则，因此BAC-Detect无法判断
    """
    global API_RULES
    if API_RULES is None:
        with open(rule_path, 'r', encoding='UTF-8') as f:
            API_RULES = json.load(f)

    apis = []  # API列表
    rules = []  # 对应的关联规则列表
    for api_rule in API_RULES:
        rule = api_rule['rules']
        rules.append([rule['rule_dict_v'], rule['rule_dict']])
        apis.append(API(api_rule))

    df_test_lines = [user_data.iloc[i:i + 1] for i in range(len(user_data))]
    y_pred = []
    for df_test_line in df_test_lines:
        is_bad = -1
        for i in range(len(apis)):
            if apis[i].matches(df_test_line.to_dict(orient='records')[0]):
                rule_dict_v = rules[i][0]
                rule_dict = rules[i][1]
                if rule_dict_v is not None:
                    # 若"待测API配置文件"中有此流量对应的API，且数据集中有足够的流量用以建立关联规则
                    # 则调用BAC-Detect的异常检测方法对此条流量进行检测
                    bad_v = anomaly_identify(df_test_line, ukey, rule_dict_v, mode='v', new_user_pass=True)
                    bad_h = anomaly_identify(df_test_line, ukey, rule_dict, mode='h', bad_list=bad_v.keys(),
                                             new_user_pass=True)
                    bad = {**bad_h, **bad_v}
                    if len(list(bad.keys())) > 0:
                        is_bad = 1
                    else:
                        is_bad = 0
        y_pred.append(is_bad)
    # y_test = []
    # for test_line in user_data.values:
    #     y_test.append(test_line[5])
    #
    # accuracy = accuracy_score(y_test, y_pred)
    # report = classification_report(y_test, y_pred)
    #
    # # print(y_pred)
    # # print(f"Accuracy: {accuracy}")
    # # print("Classification Report:")
    # # print(report)

    return y_pred


def gen_IVD_HTTP_report(train_path, val_path, test_path, ukey="_identity", APISetIndex=0, test_type='Malicious',
                        timestamp=None):
    df_train, df_val, df_test = read_data(train_path, val_path, test_path)
    rule_dict_v = functional_based_rule_extract(df_train, ukey)
    rule_dict = object_based_rule_extract(df_train, ukey)
    rule_dict_v = val(df_val, ukey, rule_dict_v, mode='v')
    rule_dict = val(df_val, ukey, rule_dict)
    bad_v = anomaly_identify(df_test, ukey, rule_dict_v, mode='v')
    bad_h = anomaly_identify(df_test, ukey, rule_dict, mode='h', bad_list=bad_v.keys())
    bad = {**bad_h, **bad_v}
    requests_list = df_test.values

    y_pred = []
    y_test = []
    for i in range(len(requests_list)):
        y_test.append(requests_list[i][5])
        if i in bad.keys():
            y_pred.append(1)
        else:
            y_pred.append(0)

    df_test['y_pred'] = y_pred
    grouped = df_test.groupby('user_index')

    pred = []
    test = []
    for name, group in grouped:
        if 1 in group['y_pred'].values:
            pred.append(1)
        else:
            pred.append(0)
        test.append(group['user_type'].values[0])

    def classification_report(test_labels, predictions, pred_scores=None):
        from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, precision_score, \
            recall_score

        # 计算各项指标
        acc = accuracy_score(test_labels, predictions)
        f1 = f1_score(test_labels, predictions)
        mcc = matthews_corrcoef(test_labels, predictions)
        auc = roc_auc_score(test_labels, (pred_scores if pred_scores is not None else predictions))
        p = precision_score(test_labels, predictions)  # 查准率
        r = recall_score(test_labels, predictions)  # 召回率

        # 结果保留4位小数
        acc = round(acc, 4)
        f1 = round(f1, 4)
        mcc = round(mcc, 4)
        auc = round(auc, 4)
        p = round(p, 4)
        r = round(r, 4)

        # 导入sklearn.metrics以获取详细分类报告
        import sklearn.metrics

        # 返回包含所有指标的报告
        return f"acc={acc} f1={f1} mcc={mcc} auc={auc} p={p} r={r} \n {sklearn.metrics.classification_report(test_labels, predictions, digits=4)}"

    report_filename = f"Test_for_IVD_HTTP_{timestamp}.txt"

    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           f'{report_filename}.csv'), 'a', encoding='UTF-8') as f:
        f.write(f'APISet{APISetIndex}_{test_type}\n{classification_report(test, pred)}\n\n')


MIN_DATA_SIZE_THRESHOLD = 4


def mining_rules_foreach_apis(ukey, df_train, df_val, api_config_path):
    """
    对于待测API配置文件中的API，从训练集和验证集中挖掘关联规则
    :param ukey: 用户授权字段名称
    :param df_train, df_val: 训练/验证集DataFrame
    :param api_config_path: 待测API配置文件路径(yaml文件)
    """
    apis = load_customized_apis(yaml_file_path=api_config_path)
    rules = []
    for api in apis:
        # 从数据集中筛选出此API的相关流量
        df_train_api = api.filter_df(df_train)
        df_val_api = api.filter_df(df_val)

        # 数据集中是否有足够多的关于此API的流量
        if len(df_train_api) + len(df_val_api) >= MIN_DATA_SIZE_THRESHOLD:
            # 重新按3:1划分训练集和测试集
            df_api = pd.concat([df_train_api, df_val_api], ignore_index=True).sample(frac=1).reset_index(drop=True)
            split_index = int(len(df_api) * 0.75)
            df_train_api = df_api.iloc[:split_index]
            df_val_api = df_api.iloc[split_index:]

            # 利用原BAC-Detect算法中的功能级和对象级规则提取方法，挖掘关联规则
            rule_dict_v = functional_based_rule_extract(df_train_api, ukey)
            rule_dict = object_based_rule_extract(df_train_api, ukey)
            rule_dict_v = val(df_val_api, ukey, rule_dict_v, mode='v')
            rule_dict = val(df_val_api, ukey, rule_dict)
            rules.append([rule_dict_v, rule_dict])
        else:
            rules.append([None, None])
    return apis, rules

