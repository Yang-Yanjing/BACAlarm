import matplotlib.pyplot as plt
import numpy as np

# ====== 全局字体与样式设置 ======
# ====== 全局字体与样式设置 ======
plt.rcParams['font.family'] = ['Times New Roman']  # 更改为 Times New Roman
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
plt.rcParams['font.weight'] = 'bold'          # 加粗


# ====== 数据 ======
apps = ['Memos', 'Humhub']
methods = ['BacAlarm', 'K-means', 'DBSCAN', 'Spectral']

# F1 scores (Accuracy) for Memos and Humhub
f1_scores = np.array([
    [95.7, 90.5, 91.7, 94.4],  # Memos
    [100.0, 86.7, 94.2, 85.0],  # Humhub
])

# Recall or Precision for Memos and Humhub (example data)
recall_scores = np.array([
    [95.8, 79.2, 87.5, 70.8],  # Memos
    [100.0, 88.2, 88.9, 81.0],  # Humhub
])

# ====== 绘图设置 ======
x = np.arange(len(apps))  # 项目的位置
width = 0.2  # 每根柱子的宽度
colors = ['#234669', '#3e739e', '#e6e3e6', '#edc8a4']  # 每个方法不同的颜色

# 创建两个子图：一个显示 F1 score（准确率），另一个显示 Recall 或 Precision
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # 调整figsize为更瘦的图

# ====== F1 score Plot (Accuracy) ======
for i, (method, color) in enumerate(zip(methods, colors)):
    ax1.bar(x + i*width - 1.5*width, f1_scores[:, i], width, 
            label=method, color=color, edgecolor='black', alpha=0.9)  # 添加边框
    for j, v in enumerate(f1_scores[:, i]):
        ax1.text(x[j] + i*width - 1.5*width, v + 0.008, f'{v:.1f}',  # 保留一位小数
                 ha='center', va='bottom', fontsize=18, fontweight='bold', color='black')

ax1.set_xticks(x)
ax1.set_xticklabels(apps, fontweight='bold', fontsize=30)
ax1.set_ylabel('Precision', fontweight='light', fontsize=30)
ax1.set_ylim(65, 115)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

# ====== Recall Plot ======
for i, (method, color) in enumerate(zip(methods, colors)):
    ax2.bar(x + i*width - 1.5*width, recall_scores[:, i], width, 
            label=method, color=color, edgecolor='black', alpha=0.9)  # 添加边框
    for j, v in enumerate(recall_scores[:, i]):
        ax2.text(x[j] + i*width - 1.5*width, v + 0.008, f'{v:.1f}',  # 保留一位小数
                 ha='center', va='bottom', fontsize=18, fontweight='bold', color='black')

ax2.set_xticks(x)
ax2.set_xticklabels(apps, fontweight='bold', fontsize=30)
ax2.set_ylabel('Recall', fontweight='light', fontsize=30)
ax2.set_ylim(65, 115)
# 只在右边显示图例
ax2.legend(frameon=False, ncol=2, fontsize=20)
ax2.grid(axis='y', linestyle='--', alpha=0.5)

# 调整布局并保存图形为SVG
plt.tight_layout()
plt.savefig('API_Discovery.svg', format='svg', dpi=300, bbox_inches='tight')
plt.show()
