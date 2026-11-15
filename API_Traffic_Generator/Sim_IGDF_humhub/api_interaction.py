import datetime
from urllib.parse import quote_plus, urlsplit
import requests

from config.basic import *
from config.log import LOGGER


def call_api(api, url, data, cookie_list):
    method = api.method.upper()

    cookies = {}
    try:
        for cookie in cookie_list:
            cookies[cookie['name']] = cookie['value']
    except Exception as e:
        LOGGER.warning(f'Cookie解析失败: {e}')
        cookies = {}

    data = {} if data is None else data
    if "" in data:
        del data[""]

    request_body_size = len(str(data).encode('utf-8'))  # 计算请求体大小
    start_time = datetime.datetime.now()  # 请求开始时间

    response = None
    try:
        if not URL_ENCODING_CONVERT.get(CURR_APP_NAME, False):
            response = requests.request(
                method, url, json=data, cookies=cookies, headers=NECESSARY_HEADERS.get(CURR_APP_NAME, {})
            )
        else:
            url = url_encoding(url)
            response = requests.request(
                method, url, data=data, cookies=cookies, headers=NECESSARY_HEADERS.get(CURR_APP_NAME, {})
            )
    except Exception as e:
        
        LOGGER.error(f'API调用异常: {e}')
        # 创建一个模拟的 response 对象字段
        class DummyResponse:
            status_code = 0
            text = ''
            content = b''
            request = type('r', (), {'method': method, 'url': url, 'headers': {}, 'body': None})()
        response = DummyResponse()

    end_time = datetime.datetime.now()
    execution_time = (end_time - start_time).total_seconds() * 1000

    try:
        api_endpoint = urlsplit(url).path
    except Exception:
        api_endpoint = "invalid_url"

    try:
        response_body_size = len(response.text.encode('utf-8'))
    except Exception:
        response_body_size = 0

    timestamp = datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')

    calling_info = {
        'timestamp': timestamp,
        'api_endpoint': api_endpoint,
        'http_method': method,
        'request_body_size': request_body_size,
        'response_body_size': response_body_size,
        'response_status': getattr(response, 'status_code', 0),
        'execution_time': execution_time,
        'status_code': getattr(response, 'status_code', 0),
        'method': getattr(response.request, 'method', method),
        'url': getattr(response.request, 'url', url),
        'header': getattr(response.request, 'headers', {}),
        'data': None if len(data) == 0 else data,
        'response': str(getattr(response, 'content', b''))
    }

    LOGGER.info(f'Status: {calling_info["status_code"]} 调用API: {method} {url} {data}')
    return calling_info
