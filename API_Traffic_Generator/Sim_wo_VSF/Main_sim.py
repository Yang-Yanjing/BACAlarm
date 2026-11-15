# traffic_data_generation.py
import os
import random
from os.path import dirname, exists
import sys
import pandas as pd

# === 你的原有依赖 ===
from RAG_Agent.agent import Agent, save_agents_to_file, load_agents_from_file
from config.basic import *           # 提供 CURR_APP_NAME, LLM_MODEL_NAME, TEST 等
from config.log import LOGGER
from config.traffic_data import *    # 提供 NORMAL_USER_NUM, MALICIOUS_USER_NUM, ACTION_STEP
from param_injection import param_injection_for_api_seq
from VSF_agent import generate_vsf_agents_json


def _paths():
    """集中管理路径，避免到处拼接。"""
    base_dir = dirname(__file__)
    json_path  = f"{base_dir}/serialized_llm_agents/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_Alab'}.json"
    csv_path   = f"{base_dir}/simulated_traffic_data/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_Alab'}.csv"
    final_path = f"{base_dir}/simulated_traffic_data/{LLM_MODEL_NAME}/{CURR_APP_NAME}{'_Alab'}_final.csv"
    return base_dir, json_path, csv_path, final_path


# ---------------------------
# 1) 生成 JSON（带跳过逻辑）
# ---------------------------
def generate_agents_json(force: bool = False) -> str:
    """
    生成 Agents 的 JSON（API 序列等）。如果已有标志（即 JSON 文件存在）且未 force，则跳过。
    返回：JSON 文件路径
    """
    Agent.cinit()

    base_dir, json_path, _, _ = _paths()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    # 标志：JSON 文件是否已存在
    if exists(json_path) and not force:
        LOGGER.info(f"[SKIP] 检测到已存在序列化文件：{json_path}，跳过 Agent 生成阶段。")
        return json_path

    # 重新生成
    LOGGER.info("[RUN] 开始生成新的 Agents 数据集...")
    users = []
    # 正常用户
    for role in NORMAL_USER_NUM[CURR_APP_NAME]:
        unlogged = True if role == 'unlogged_in_user' else False
        for _ in range(NORMAL_USER_NUM[CURR_APP_NAME][role]):
            users.append(Agent(role=role,
                               action_step=ACTION_STEP[CURR_APP_NAME],
                               malicious=False,
                               unlogged=unlogged))
    # 恶意用户
    for role in MALICIOUS_USER_NUM[CURR_APP_NAME]:
        unlogged = True if role == 'unlogged_in_user' else False
        for _ in range(MALICIOUS_USER_NUM[CURR_APP_NAME][role]):
            users.append(Agent(role=role,
                               action_step=ACTION_STEP[CURR_APP_NAME],
                               malicious=True,
                               unlogged=unlogged))

    random.shuffle(users)

    # 执行并生成 API 序列
    for idx, user in enumerate(users, 1):
        user.exec()
        LOGGER.info(f"{CURR_APP_NAME} {LLM_MODEL_NAME} 已生成 {idx}/{len(users)} 个 API 序列")

    save_agents_to_file(users, json_path)
    LOGGER.info(f"[DONE] 已将 Agents（含 API 序列）序列化至：{json_path}")
    return json_path


# ---------------------------------------
# 2) 从 JSON 生成 CSV（带跳过 & 纯函数化）
# ---------------------------------------
def build_traffic_csv_from_json(force: bool = False) -> str:
    """
    从已生成的 Agents JSON 构建流量 CSV。如果 CSV 已存在且未 force，则跳过。
    返回：CSV 文件路径
    """
    base_dir, json_path, csv_path, _ = _paths()
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if exists(csv_path) and not force:
        LOGGER.info(f"[SKIP] 检测到已存在流量数据文件：{csv_path}，跳过 CSV 生成阶段。")
        return csv_path

    if not exists(json_path):
        raise FileNotFoundError(f"未找到 Agents JSON：{json_path}。请先运行 generate_agents_json()。")

    LOGGER.info("[RUN] 开始从 JSON 生成流量数据 CSV...")
    users = load_agents_from_file(json_path)

    final_data_set = []
    user_index = 0
    data_index = 0

    for user in users:
        # param_injection_for_api_seq 负责生成每条调用（含 data_valid / seq_valid / user_type / data_type 等）
        user_data, seq_valid = param_injection_for_api_seq(
            api_title_seq=user.api_sequence,
            uname=user.uname,
            unlogged=user.unlogged,
            action_type_seq=user.action_type_seq,
            malicious=user.malicious
        )

        # 追加 user_index 和流水号（Unnamed: 0）
        for i in range(len(user_data)):
            user_data[i].append(user_index)   # user_index
            user_data[i].append(data_index)   # Unnamed: 0
            data_index += 1

        final_data_set.extend(user_data)
        user_index += 1
        LOGGER.info(f"[CSV] 完成 {user_index}/{len(users)} 个用户流量生成：user={user.uname}, malicious={user.malicious}")

    # 与原脚本一致的列定义与顺序
    df = pd.DataFrame(final_data_set, columns=[
        'username', 'timestamp', 'http_method', 'url', 'api_endpoint', 'header', 'data',
        'request_body_size', 'response_body_size', 'originial_status', 'revised_status', 'execution_time',
        'data_valid', 'seq_valid', 'user_type', 'data_type', 'user_index', 'Unnamed: 0'
    ])

    df = df[['user_index', 'username', 'Unnamed: 0', 'timestamp', 'http_method', 'url', 'api_endpoint',
             'header', 'data', 'request_body_size', 'response_body_size', 'originial_status',
             'revised_status', 'execution_time', 'user_type', 'data_type', 'data_valid', 'seq_valid']]

    df.to_csv(csv_path, index=False)
    LOGGER.info(f"[DONE] 流量数据 CSV 生成完成：{csv_path}")
    return csv_path


# ------------------------------------------------
# 3) 根据 CSV 过滤得到最终数据（带跳过逻辑）
# ------------------------------------------------
def filter_data_sequences_from_csv(ratio: float = 0.5, force: bool = False) -> str:
    """
    读取 CSV，按 username/user_type 分组，保留每组中“更合法”的流量序列，目标总序列数 = total * ratio。
    若最终文件已存在且未 force，则跳过。
    返回：最终 CSV 路径（*_final.csv）
    """
    base_dir, _, csv_path, final_path = _paths()
    os.makedirs(os.path.dirname(final_path), exist_ok=True)

    if exists(final_path) and not force:
        LOGGER.info(f"[SKIP] 检测到已存在筛选后流量数据：{final_path}，跳过过滤阶段。")
        return final_path

    if not exists(csv_path):
        raise FileNotFoundError(f"未找到原始 CSV：{csv_path}。请先运行 build_traffic_csv_from_json()。")

    LOGGER.info("[RUN] 开始筛选合法流量序列...")
    data = pd.read_csv(csv_path)

    # 分组
    groups = data.groupby(['username', 'user_type'])
    sequence_counts = groups['user_index'].nunique()
    total_sequences = int(sequence_counts.sum())

    if total_sequences == 0:
        LOGGER.warning("[FILTER] 无序列可筛选。")
        # 写出空表以完成阶段产物
        data.head(0).to_csv(final_path, index=False)
        return final_path

    # 各分组占比 & 目标保留数
    ratios = sequence_counts / total_sequences
    target_total = max(1, int(total_sequences * ratio))  # 至少保留 1
    target_counts = (ratios * target_total).astype(int)

    # 保证四舍五入后的总和不为 0
    if target_counts.sum() == 0:
        # 将最大组强制保留 1
        max_key = sequence_counts.idxmax()
        target_counts[max_key] = 1

    reduced_data = []
    for (username, user_type), group in groups:
        current_count = int(sequence_counts[(username, user_type)])
        target_count = int(target_counts[(username, user_type)])

        if current_count == 0 or target_count == 0:
            continue

        # 每个 user_index 是一个序列，计算该序列内“不合法条目占比”
        sequences = group.groupby('user_index')
        invalid_ratios = sequences['data_valid'].apply(lambda x: (x == False).sum() / len(x))

        # 从“不合法占比低（更合法）”到高排序，保留更合法的 target_count 个
        # 你的原逻辑是先按降序再切片，我这里改成升序，更符合“优先保留更合法”的直觉
        sorted_sequences = invalid_ratios.sort_values(ascending=True).index

        # 若 target_count 超出，做安全切片
        target_count = min(target_count, len(sorted_sequences))
        selected_sequences = list(sorted_sequences[:target_count])

        selected_data = group[group['user_index'].isin(selected_sequences)]
        reduced_data.append(selected_data)

    if len(reduced_data) == 0:
        LOGGER.warning("[FILTER] 筛选后无数据。输出空表。")
        data.head(0).to_csv(final_path, index=False)
        return final_path

    result = pd.concat(reduced_data, ignore_index=True)
    result.to_csv(final_path, index=False)
    LOGGER.info(f"[DONE] 已完成筛选并保存至：{final_path}")
    return final_path


if __name__ == '__main__':
    LOGGER.info(f"启动 {CURR_APP_NAME} 流量数据生成流程（拆分版）...")
    
    json_path = generate_vsf_agents_json()
    # 1) 若有 JSON 标志则自动跳过
    json_path  = generate_agents_json(force=False)
    # 2) 基于 JSON 产出 CSV（存在则跳过）
    csv_path   = build_traffic_csv_from_json(force=False)
    
    # 消融幻觉消除
    # # 3) 基于 CSV 筛选产出最终文件（存在则跳过）
    # final_path = filter_data_sequences_from_csv(ratio=0.5, force=False)
    # LOGGER.info(f"[ALL DONE] JSON: {json_path}\n            CSV: {csv_path}\n            FINAL: {final_path}")
