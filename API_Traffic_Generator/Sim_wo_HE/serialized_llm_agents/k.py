import json


a={
        "role": "ordinary_user",
        "action_step": 15,
        "malicious": True,
        "unlogged": False,
        "api_sequence": ["API_5", "API_8", "API_39", "API_131", "API_134", "API_117", "API_120", "API_5", "API_8", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39", "API_39"],
        "api_malicious_seq": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "action_type_seq": [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        "uname": "userG"
    }

js=json.load('test.json')
print(len(a['api_sequence']))
print(len(a["action_type_seq"]))