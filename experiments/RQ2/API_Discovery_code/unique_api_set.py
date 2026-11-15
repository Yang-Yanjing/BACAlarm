import pandas as pd

# 加载Excel文件
file_path = 'D:/User/桌面/API资产发现 9-27/API资产发现 9-27/API资产发现代码/MixSaaS-Flow.xlsx'
df = pd.read_excel(file_path)

# 提取所有唯一URL
# 假设URL在DataFrame的第2列
unique_urls = set(df.iloc[:, 1])

# 按字母顺序排序并打印
sorted_urls = sorted(unique_urls)
for url in sorted_urls:
    print(url)

# 保存到文件
with open('all_unique_urls.txt', 'w', encoding='utf-8') as f:
    for url in sorted_urls:
        f.write(f"{url}\n")

print(f"\n共发现 {len(sorted_urls)} 个唯一URL")


