import os
ROOT_URL = {
    'humhub': os.getenv('HUMHUB_BASE_URL', 'http://127.0.0.1:8082'),
    'memos': os.getenv('MEMOS_BASE_URL', 'http://127.0.0.1:5230'),
}