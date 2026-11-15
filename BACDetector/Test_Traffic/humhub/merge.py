import pandas as pd
import glob

csv_files = glob.glob("*.csv")

dfs = []
offset = 0

for f in csv_files:
    df = pd.read_csv(f)
    # 给当前文件加上偏移量，确保不重复
    df["user_index"] = df["user_index"] + offset
    dfs.append(df)
    # 更新偏移量：下一个文件在当前最大基础上加上最大user_index
    offset = df["user_index"].max() + 1

# 合并
merged = pd.concat(dfs, ignore_index=True)
merged.to_csv("humhub.csv", index=False)

print("✅ 合并完成，输出文件：memos.csv（保证 user_index 唯一）")
