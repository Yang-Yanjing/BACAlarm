import datetime
import os
from tqdm import tqdm
from IVD_HTTP.IVD_HTTP import gen_IVD_HTTP_report

ukeys = {
    'humhub': '_identity',
    'memos': 'memos.access-token',
}

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H_%M_%S")

# Assuming 'ukeys' and 'timestamp' are already defined somewhere

for APISetIndex in tqdm(range(1, 9), desc="API Set Index", ncols=100):
    for test_type in ['Malicious', 'Exploited']:
        app = 'humhub' if APISetIndex < 6 else 'memos'
        
        # Using tqdm for the inner loop as well
        tqdm.write(f"Processing {app} with APISet{APISetIndex} and test type {test_type}")
        
        gen_IVD_HTTP_report(
            ukey=ukeys[app],
            train_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IVD_HTTP', 'data', 'train',
                                    f'{app}_train.csv'),
            val_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IVD_HTTP', 'data', 'train',
                                  f'{app}_val.csv'),
            test_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'IVD_HTTP', 'data', 'test',
                                   f'APISet{APISetIndex}_{test_type}.csv'),
            APISetIndex=APISetIndex,
            test_type=test_type,
            timestamp=timestamp
        )

