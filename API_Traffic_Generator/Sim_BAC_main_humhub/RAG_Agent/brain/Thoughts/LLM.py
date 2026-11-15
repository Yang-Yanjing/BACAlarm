import os
import time
from openai import OpenAI, APIConnectionError, APITimeoutError, APIError


# ===========================
# Base Client
# ===========================
class BaseClient:
    """所有 AI Client 的基类，包含失败重试机制和超时控制"""

    def __init__(self, model_name: str, api_key_env: str, base_url: str = None, specific_api_key: bool = False):
        self.model_name = model_name
        self.api_key = api_key_env if specific_api_key else os.getenv(api_key_env)
        if not self.api_key:
            raise ValueError(f"API Key 未找到，请设置环境变量 {api_key_env}")
        self.base_url = base_url

    def _retry(self, func, *args, **kwargs):
        """执行带有超时控制和特定异常捕获的 API 调用"""
        wait_times = [2, 4, 8, 16]
        for attempt, wait_time in enumerate(wait_times, start=1):
            try:
                return func(*args, **kwargs)
            except (APITimeoutError, APIConnectionError) as e:
                print(f"⚠️ 第 {attempt} 次尝试失败（超时/连接错误）：{str(e)}，等待 {wait_time}s 后重试...")
                time.sleep(wait_time)
            except APIError as e:
                print(f"❌ API 错误（不可重试）：{str(e)}")
                break
            except Exception as e:
                print(f"❌ 其他未知异常：{str(e)}")
                break
        print("🚫 多次重试后仍失败，返回错误信息。")
        return "thinking failure..."


# ===========================
# DeepSeek Client
# ===========================
class DeepSeekClient(BaseClient):
    def __init__(self, model_name: str = "deepseek-v3.1"):
        super().__init__(model_name, "ALI_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def Think(self, prompts: list) -> str:
        print("📤 正在调用 deepseek-v3.1 模型")
        return self._retry(self._call_api, prompts)

    def _call_api(self, prompts):
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=prompts,
            timeout=30  # 设置 10 秒超时时间
        )
        return completion.choices[0].message.content


# ===========================
# Qwen Client
# ===========================
class QwenClient(BaseClient):
    def __init__(self, model_name: str = "qwen-max"):
        super().__init__(model_name, "ALI_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def Think(self, prompts: list) -> str:
        print("📤 正在调用 qwen-max 模型")
        return self._retry(self._call_api, prompts)

    def _call_api(self, prompts):
        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=prompts,
            timeout=30  # 设置 10 秒超时时间
        )
        return completion.choices[0].message.content


class IntClient(BaseClient):
    def __init__(self, 
                 model_name: str = "gpt-5-mini",
                 model: str = "gpt-5-mini",
                 api_key: str = os.environ.get("LLM_API_KEY"),
                 base_url: str = "https://api.nuwaapi.com/v1"):
        super().__init__(model, api_key, base_url, specific_api_key=True)
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    
    def _call_api(self, prompts):
        import requests
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json={
                "model": self.model,
                "messages": prompts
            },
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content']
        raise Exception(f"请求失败: {response.status_code} - {response.text}")
    
    def Think(self, prompts: list) -> str:
        print("📤 正在调用 GPT 模型")
        print(self._retry(self._call_api, prompts))
        return self._retry(self._call_api, prompts)


# ===========================
# 示例用法
# ===========================
if __name__ == "__main__":
    try:
        # DeepSeek 示例
        deepseek_client = DeepSeekClient(model_name="deepseek-v3.1")
        deepseek_response = deepseek_client.Think([{"role": "user", "content": "你是谁？"}])
        print("🤖 DeepSeek 最终答案：", deepseek_response)

        # Qwen 示例
        qwen_client = QwenClient(model_name="qwen-max")
        qwen_response = qwen_client.Think([{"role": "user", "content": "你是谁？"}])
        print("🤖 Qwen 最终答案：", qwen_response)

        GPT_client = IntClient(model_name="o1")
        GPT_response = GPT_client.Think([{"role": "user", "content": "你是谁？"}])
        print("🤖 GPT 最终答案：", GPT_response)

    except Exception as e:
        print("❗运行失败：", e)
