
from urllib.parse import unquote

import os
import pandas as pd


def url_decoding(url):
    if '/index.php?r=' not in url:
        return url
    r_value = url.split('/index.php?r=')[1].split('&')[0]
    l_value = url.split('/index.php?r=')[0]
    query_params = '&'.join(url.split('&')[1:]) if '&' in url else ''
    res = unquote(f"{l_value}/{r_value}")
    if query_params:
        res += f"?{query_params}"
    return res


for APISetIndex in range(1, 11):
    for test_type in ['Malicious', 'Exploited']:
        test_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))))), 'test_data', f'APISet{APISetIndex}', f'{test_type}.csv')
        test_df = pd.read_csv(test_path)
        test_df['Unnamed: 0'] = list(range(len(test_df)))
        test_df['method'] = test_df['http_method']
        test_df['type'] = test_df['user_type']
        test_df = test_df[['Unnamed: 0', 'method', 'url', 'header', 'data', 'type', 'user_index', 'user_type']]
        test_df['url'] = test_df['url'].apply(url_decoding)
        test_df.to_csv(f'APISet{APISetIndex}_{test_type}.csv', index=False)
