import sys
import os
import json
import random
import logging
import re

from os.path import dirname

# 自动添加 LLM.py 所在的路径，防止 ModuleNotFoundError
current_dir = os.path.dirname(os.path.abspath(__file__))
thoughts_dir = os.path.join(current_dir, "Thoughts")
sys.path.append(thoughts_dir)

# from RAG_Agent.brain.Thoughts.LLM import GPTClient, QwenClient, DeepSeekClient, LlamaClient, GPTO1Client, AivueClient
from RAG_Agent.brain.Thoughts.LLM import QwenClient, DeepSeekClient, IntClient
class Brain:
    def __init__(self, model_name, project_name):
        """初始化 Brain 实例"""
        self.project_name = project_name
        self.client = self._select_client(model_name)
        self.chat_history = []

        # 初始化日志
        self.logger = self.setup_logger()

        # 加载知识库
        self.load_knowledge()

    def _select_client(self, model_name):
        """选择对应的 LLM Client"""
        model_mapping = {
            # "gpt-4o-mini": GPTClient,
            "qwen-max": QwenClient,
            "deepseek-r1": DeepSeekClient,
            "gpt-5": IntClient
            # "llama3.3-70b-instruct": LlamaClient,
            # "o1-preview": GPTO1Client,
            # "o1-mini": GPTO1Client,
            # "llama3.1:8b": LlamaClient,
            # "Llama2-7b-chat-v2": LlamaClient,
            # "llama3.2-90b-vision-instruct": LlamaClient,
            # "llama-3.1-405B-instruct": AivueClient,
            # "gpt-4o": AivueClient,
            # "o1-mini": AivueClient,
            # "qwen-plus": QwenClient
        }

        if model_name not in model_mapping:
            raise ValueError(f"Unsupported model name: {model_name}")

        return model_mapping[model_name](model_name=model_name)

    def setup_logger(self):
        """配置日志"""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

        file_handler = logging.FileHandler(f'{os.path.dirname(os.path.abspath(__file__))}/log/brain_log.log')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        return logger

    def load_knowledge(self):
        """加载知识库"""
        try:
            knowledge_file = f'{dirname(__file__)}/api_knowledge_base/{self.project_name}_knowledge.json'

            if os.path.exists(knowledge_file):
                with open(knowledge_file, 'r', encoding='utf-8') as f:
                    knowledge = json.load(f)

                self.documents = knowledge.get('API_info_set', [])
                self.func_description = knowledge.get('func_description', {})
                self.role_set = knowledge.get('role_info_set', [])
                self.normal_seqs = knowledge.get('normal_API_sequences', [])
                self.malicious_seqs = knowledge.get('malicious_API_sequences', [])
                    
        except Exception as e:
            self.logger.error(f"Failed to load knowledge base: {e}", exc_info=True)
            raise

    def build_context_prompt(self, action_step, malicious):
        """构造上下文提示"""
        return (
            f"Imagine a web application with the following functionality:\n{self.func_description}\n"

            f"The following is part of the API documentation of this application, "
            f"which contains the functional description information and permission information for each API:\n{self.documents}\n"

            f"The application has basic permission control mechanisms. Below are some examples of user behaviors:\n"
            f"{'Normal' if not malicious else 'Malicious'} user behavior examples: {random.shuffle(self.normal_seqs if not malicious else self.malicious_seqs)}\n"

            f"Normal user will not perform any malicious unauthorized operations or unauthorized attempt operations. "
            f"Malicious users always mix normal operations with unauthorized (attempted unauthorized) operations. "
            f"Malicious users almost always repeatedly attempt to call one or two API in very large numbers to achieve malicious unauthorized access. "
            f"The successive operations of malicious users may seem to have no logical connection, and the operation sequence is chaotic and irregular - just as if the order of a relatively long operation sequence has been disrupted.\n"

            f"Your task is using the above - mentioned API documentation to generate an API call sequence based on user roles and behavior patterns. "
            f"You can refer to the above behavior examples, but please make full use of the information in the above - mentioned API documentation to ensure the diversity of the API call sequence and fully explore the behavior patterns of various normal and malicious users. "
            f"Please ensure that your API call sequence is not overly similar to the above behavior examples.\n"
            
            f"The length of the API call sequence of malicious users is preferably over 16. "
            f"The length of the API call sequence of normal users is unrestricted. It may be very short (about 5 API calls) or very long (more than 30 API calls). "
            f"However, you will generate longer sequences (more than {action_step} API calls) with a relatively higher probability.\n"

            f"The response must only be in JSON format: {{'api_seq': ['API_1', 'API_3'], 'malicious_sign_seq': [0,1]}}\n"
            f"The 'malicious_sign_seq' therein indicates whether each API call in the API call sequence is a malicious unauthorized (attempted unauthorized) operation. 0 represents a normal operation, and 1 represents a malicious unauthorized or unauthorized attempt operation."
        )

    def query_for_api_seq(self, prompt, action_step, malicious):
        """调用 LLM 生成 API 调用序列，确保返回符合 gen_api_seq 需要的格式"""
        self.context_prompt = self.build_context_prompt(action_step, malicious)
        try:
            messages = [
                {"role": "system", "content": self.context_prompt},
                {"role": "user", "content": prompt}
            ]

            answer = self.client.Think(messages)
            self.logger.info(f"Query: {prompt}, Answer: {answer}")

            # 调用专门的解析方法
            return self._parse_llm_response_for_api_seq(answer)

        except Exception as e:
            self.logger.error(f"Failed to process LLM response: {e}", exc_info=True)
            return [], []  # 确保返回空列表，防止 unpack 失败

    def _parse_llm_response_for_api_seq(self, response):
        """解析 LLM 返回的 JSON，确保符合 gen_api_seq 需要的格式"""
        try:
            # 1. 使用正则找到 ```json ... ``` 之间的内容
            match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
            if match:
                json_str = match.group(1)  # 提取 JSON 字符串
            else:
                json_str = response  # 如果没有 ```json 包裹，直接尝试解析整个返回内容

            # 2. 解析 JSON
            parsed_data = json.loads(json_str)

            # 3. 确保返回数据格式正确
            if isinstance(parsed_data, dict) and "api_seq" in parsed_data and "malicious_sign_seq" in parsed_data:
                return parsed_data["api_seq"], parsed_data["malicious_sign_seq"]

            raise ValueError("Unexpected response format from LLM")

        except json.JSONDecodeError as e:
            self.logger.error(f"JSON decoding error: {e}\nRaw response: {response}", exc_info=True)
            return [], []  # 返回空列表，防止 unpack 失败

    def align_lists(self, seq, malicious_sign_seq):
        """确保 seq 与 malicious_sign_seq 长度一致"""
        seq_length = len(seq)
        malicious_length = len(malicious_sign_seq)

        if malicious_length > seq_length:
            # 截断第二个列表
            malicious_sign_seq = malicious_sign_seq[:seq_length]
        elif malicious_length < seq_length:
            # 添加 0 到第二个列表
            malicious_sign_seq.extend([0] * (seq_length - malicious_length))
        return malicious_sign_seq

    def gen_api_seq(self, malicious, role, action_step=12):
        self.logger.info(f"gen_api_seq()方法参数: malicious={malicious}, role={role}, action_step={action_step}")

        """生成 API 调用序列，确保返回 3 个值"""

        # **构造 LLM 提示**
        prompt = (
            f"Assume you are a user with role: {self.role_set[role]}.\n"
        )
        if malicious:
            prompt += (
                f"You are a malicious user who will attempt privilege escalation by making unauthorized API calls. "
                f"You will mix normal operations with unauthorized (attempted unauthorized) operations. "
            )
            if random.random() > 0.4:
                prompt += f"You will repeatedly attempt to call one or two API in very large numbers to achieve malicious unauthorized access. "
            else:
                prompt += f"Your successive operations will seem to have no logical connection, and the operation sequence is chaotic and irregular - just as if the order of a relatively long operation sequence has been disrupted.\n"
        else:
            prompt += "You are a normal user who will not perform any malicious unauthorized operations or unauthorized attempt operations. "
            prompt += (
                f"You will not perform any malicious unauthorized operations or unauthorized attempt operations.\n"
            )
        prompt += (
            "Your response MUST be in the following JSON format, and you MUST NOT include any explanations:\n"
            "```json\n"
            "{\n"
            '  "api_seq": ["API_1", "API_3", "API_5"],\n'
            '  "malicious_sign_seq": [0, 1, 0]\n'
            "}\n"
            "```\n"
        )

        # **调用 query_for_api_seq**
        seq, malicious_sign_seq = self.query_for_api_seq(prompt, action_step, malicious)

        # **确保返回格式正确**
        if not isinstance(seq, list) or not isinstance(malicious_sign_seq, list):
            self.logger.error(f"Invalid LLM response format: seq={seq}, malicious_sign_seq={malicious_sign_seq}")
            seq, malicious_sign_seq = [], []  # **防止 `NoneType` 错误**
        malicious_sign_seq = self.align_lists(seq, malicious_sign_seq)

        self.logger.info(f"gen_api_seq()方法返回: seq={seq}, malicious_sign_seq={malicious_sign_seq}")
        return seq, malicious_sign_seq
