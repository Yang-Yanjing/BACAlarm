from urllib.parse import urlparse, parse_qs
import yaml


class API:
    """
    描述某个API的格式：方法、路径、路径变量表和查询参数表
    无需包含POST方法的请求体
    """
    def __init__(self, api):
        self.method = api['method']
        self.path = api['path']
        if 'param-indexes' in api:
            self.param_indexes = api['param-indexes']
        elif 'param_indexes' in api:
            self.param_indexes = api['param_indexes']
        else:
            self.param_indexes = []
        self.queries = [] if 'queries' not in api else api['queries']

    def filter_df(self, data):
        return data[data.apply(self.matches, axis=1)]

    def matches(self, row):
        """
        判断流量数据是否属于当前API
        :param row: DataFrame行，代表一条流量
        """
        # print(row['method'])
        # print(self.__dict__)
        if row['method'].lower() != self.method.lower():
            return False

        data_url = urlparse(row['url'])
        data_query = parse_qs(data_url.query)
        data_path_segments = data_url.path.split('/')
        data_path_segments = [seg for seg in data_path_segments if seg]

        api_path_segments = self.path.split('/')
        api_path_segments = [seg for seg in api_path_segments if seg]
        if list(data_query.keys()) != self.queries:
            return False
        seg_num = len(data_path_segments)
        if seg_num != len(api_path_segments):
            return False
        for i in range(len(data_path_segments)):
            if i not in self.param_indexes:
                if data_path_segments[i] != api_path_segments[i]:
                    return False

        return True


def load_customized_apis(yaml_file_path):
    """
    读取待测API配置文件中的API
    :param yaml_file_path:
    :return:
    """
    with open(yaml_file_path, 'r', encoding='utf-8') as f:
        apis = [API(api) for api in yaml.load(f.read(), Loader=yaml.FullLoader)]
    return apis
