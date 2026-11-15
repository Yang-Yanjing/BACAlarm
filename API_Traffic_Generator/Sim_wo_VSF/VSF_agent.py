# traffic_data_generation_vsf.py
# ======================================================
# ✅ 融合版：你的访问框架 + VSF 用户上下文生成逻辑（按 API_# JSON 格式修正）
# ======================================================
import os
import random
import json
from os.path import dirname, exists

# === 依赖（保持不变/可用）===
# 注：这里不再使用 save_agents_to_file / load_agents_from_file 去序列化对象，
# 直接输出/读取纯 JSON 列表，与 param_injection 的“API_#”映射对齐
from RAG_Agent.agent import Agent  # 保留导入，不强依赖
from config.basic import CURR_APP_NAME, LLM_MODEL_NAME, TARGET_NORMAL, TARGET_MALICIOUS
from config.log import LOGGER
from config.traffic_data import ACTION_STEP   # 使用项目级 action_step

# === VSF 相关依赖 ===
from config.URL import ROOT_URL
from config.crawling import AUTH
def generate_USER_INFO_UNAME_from_AUTH(AUTH: dict):
    """
    从 AUTH 配置自动生成 USER_INFO_UNAME 结构。
    按项目 -> 角色 -> [[用户列表]] 格式输出。
    例如：
    AUTH = {'memos': {'admin': [{'uname': 'admin'}], 'ordinary_user': [{'uname': 'userA'}, {'uname': 'userB'}]}}
    ->
    USER_INFO_UNAME = {'memos': {'admin': [['admin']], 'ordinary_user': [['userA','userB']]}}
    """
    USER_INFO_UNAME = {}

    for project, roles in AUTH.items():
        USER_INFO_UNAME[project] = {}
        for role, accounts in roles.items():
            if not accounts:
                USER_INFO_UNAME[project][role] = []
                continue

            # 将所有 uname 聚合为一个分组
            user_list = [acc["uname"] for acc in accounts if "uname" in acc]
            # 分组策略：每5个用户一组，可根据实际需求调整
            group_size = 5
            grouped = [user_list[i:i + group_size] for i in range(0, len(user_list), group_size)]

            USER_INFO_UNAME[project][role] = grouped

    return USER_INFO_UNAME
# 自动生成 USER_INFO_UNAME（与 AUTH 对齐）
USER_INFO_UNAME = generate_USER_INFO_UNAME_from_AUTH(AUTH)

# ======================================================
# 常量：API 池大小（需与 param_injection 内部映射一致）
# ======================================================
import json
import os

# ======================================================
# 🔁 动态加载 API 池（从 {CURR_APP_NAME}_apis.json 中提取 "number"）
# ======================================================
def _load_api_pool(curr_app_name: str):
    """
    从 ./config/apis/{CURR_APP_NAME}_apis.json 读取所有 API 编号。
    JSON 结构中应包含字段 "number": "API_xxx"。
    返回一个列表，如 ["API_0", "API_1", ...]
    """
    base_dir = os.path.dirname(__file__)
    api_json_path = os.path.join(base_dir, "RAG_Agent", "api_knowledge_base", f"{curr_app_name}_apis.json")

    if not os.path.exists(api_json_path):
        raise FileNotFoundError(f"未找到 API 定义文件: {api_json_path}")

    try:
        with open(api_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 数据结构可能是列表或带嵌套字段的 dict
        apis = []
        if isinstance(data, list):
            for item in data:
                num = item.get("number")
                if num and isinstance(num, str) and num.startswith("API_"):
                    apis.append(num)
        elif isinstance(data, dict):
            # 兼容 { "apis": [ {...}, {...} ] } 结构
            for item in data.get("apis", []):
                num = item.get("number")
                if num and isinstance(num, str) and num.startswith("API_"):
                    apis.append(num)

        if not apis:
            raise ValueError(f"{api_json_path} 中未找到任何 'number': 'API_xxx' 字段")

        return sorted(set(apis))

    except Exception as e:
        raise RuntimeError(f"解析 {api_json_path} 失败: {e}")


# ======================================================
# 路径定义
# ======================================================
def _paths():
    base_dir = dirname(__file__)
    json_path = f"{base_dir}/serialized_llm_agents/{LLM_MODEL_NAME}/{CURR_APP_NAME}_Alab.json"
    return base_dir, json_path


# ======================================================
# 一、生成 VSF Agents（输出你要求的 API_# JSON 格式）
# ======================================================
def generate_vsf_agents_json(force=False):
    """
    输出格式示例（精确对齐你的要求）：
    {
      "role": "ordinary_user",
      "action_step": 15,
      "malicious": false,
      "unlogged": false,
      "api_sequence": ["API_4", "API_7", ...],
      "api_malicious_seq": [0, 0, ...],
      "action_type_seq": [0, 0, ...],
      "uname": "userC"
    }
    """
    _,json_path = _paths()
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    if exists(json_path) and not force:
        LOGGER.info(f"[SKIP] 已存在 {json_path}")
        return json_path

    LOGGER.info(f"[RUN] 生成 VSF Agents JSON（API_# 风格） for {CURR_APP_NAME}")

    agents_json = []
    project_roles = USER_INFO_UNAME.get(CURR_APP_NAME, {})

    if not project_roles:
        LOGGER.warning(f"[VSF] 未在 USER_INFO_UNAME 中找到 {CURR_APP_NAME} 的用户信息，输出空 JSON。")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        return json_path

    # 你原先的配额（可按需调整）


    # 收集 (role, uname)
    role_user_pairs = []
    for role, user_groups in project_roles.items():
        for group in user_groups:
            for uname in group:
                role_user_pairs.append((role, uname))

    if not role_user_pairs:
        LOGGER.warning(f"[VSF] {CURR_APP_NAME} 没有任何用户信息，输出空 JSON。")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        return json_path

    roles = sorted(list(project_roles.keys()))
        # --- 动态载入 API 池 ---
    api_pool = _load_api_pool(CURR_APP_NAME)
    API_POOL_SIZE = len(api_pool)
    LOGGER.info(f"[VSF] 成功加载 {API_POOL_SIZE} 个 API 编号来自 {CURR_APP_NAME}_apis.json")

    # ---------- 正常用户 ----------
    for i in range(TARGET_NORMAL):
        role, uname = role_user_pairs[i % len(role_user_pairs)]
        # 使用项目级 ACTION_STEP，若不存在则回退 15~20
        step_cfg = ACTION_STEP.get(CURR_APP_NAME)
        if isinstance(step_cfg, int) and step_cfg > 0:
            action_step = step_cfg
        else:
            action_step = random.randint(15, 20)

        # 确保不超过 API 池大小
        action_step = min(action_step, API_POOL_SIZE)

        api_seq = random.sample(api_pool, min(action_step, len(api_pool)))
        obj = {
            "role": role,
            "action_step": action_step,
            "malicious": False,
            "unlogged": (role == "unlogged_in_user"),
            "api_sequence": api_seq,
            "api_malicious_seq": [0] * action_step,
            "action_type_seq": [0] * action_step,   # 0=读/GET，1=写/POST（与 param_injection 约定）
            "uname": uname
        }
        agents_json.append(obj)

    # ---------- 恶意用户 ----------
    for _ in range(TARGET_MALICIOUS):
        if len(roles) >= 2:
            src, dst = random.sample(roles, 2)
        else:
            src = dst = roles[0]

        uname = f"{src}_attacker_{random.randint(1000, 9999)}"

        step_cfg = ACTION_STEP.get(CURR_APP_NAME)
        if isinstance(step_cfg, int) and step_cfg > 0:
            action_step = step_cfg
        else:
            action_step = random.randint(15, 20)
        action_step = min(action_step, API_POOL_SIZE)

        legit_len = max(1, int(action_step * 0.6))
        mal_len = action_step - legit_len

        # 保证不重复（如果 action_step 很接近 API_POOL_SIZE，sample 不会报错）
        full_seq = random.sample(range(API_POOL_SIZE), action_step)
        legit_seq = full_seq[:legit_len]
        mal_seq = full_seq[legit_len:]

        api_seq = [f"API_{x}" for x in (legit_seq + mal_seq)]
        api_mal = [0] * legit_len + [1] * mal_len
        action_types = [1 if m else 0 for m in api_mal]  # 恶意段标记为“写”更容易触发策略（按需）

        obj = {
            "role": src,
            "action_step": action_step,
            "malicious": True,
            "unlogged": False,
            "api_sequence": api_seq,
            "api_malicious_seq": api_mal,
            "action_type_seq": action_types,
            "uname": uname
        }
        agents_json.append(obj)

    # --- 落盘为纯 JSON 列表 ---
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(agents_json, f, ensure_ascii=False, indent=2)

    LOGGER.info(f"[DONE] 已保存 VSF Agents JSON 至：{json_path} ；共 {len(agents_json)} 条")
    # 打印一个样例（验证格式）
    LOGGER.info(f"[DEBUG 示例]\n{json.dumps(agents_json[0], ensure_ascii=False, indent=2)[:600]} ...")
    return json_path


# ======================================================
# 主流程
# ======================================================
if __name__ == "__main__":
    LOGGER.info(f"🚀 启动 {CURR_APP_NAME} VSF 访问模拟流程（200 用户版）")
    json_path = generate_vsf_agents_json(force=False)

