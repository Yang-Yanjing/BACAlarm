import os
from pathlib import Path
import pandas as pd

# Resolve the test-data directory from this file, independent of the shell CWD.
root_dir = Path(__file__).resolve().parent

# 创建一个字典存储每个文件的结果
malicious_counts = {}

# 遍历所有子目录，寻找每个 Malicious.csv
for dirpath, dirnames, filenames in os.walk(str(root_dir)):
    for filename in filenames:
        if filename == "Malicious.csv":
            file_path = os.path.join(dirpath, filename)
            try:
                df = pd.read_csv(file_path)
                count = (df['user_type'] == 1).sum() if 'user_type' in df.columns else 0
                malicious_counts[os.path.basename(dirpath)] = count
            except Exception as e:
                malicious_counts[os.path.basename(dirpath)] = f"读取失败: {e}"

# 打印每个 APISet 的统计结果
for folder, count in malicious_counts.items():
    print(f"{folder}: user_type 为 1 的数量 = {count}")
