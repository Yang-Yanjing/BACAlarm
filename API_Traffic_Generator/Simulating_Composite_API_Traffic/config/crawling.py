import os
# TODO 爬虫配置
AUTH = {
    'humhub': {
        'admin': [
            {
                'uname': 'admin',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ],
        'ordinary_user': [
            {
                'uname': 'userA',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userB',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userC',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userD',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userE',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userF',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userG',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userH',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userI',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userJ',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userK',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userL',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            # { # 已被禁用的用户
            #     'uname': 'userM',
            #     'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            # },
            {  # 需要修改密码的用户
                'uname': 'userN',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ]
    },
    'memos': {
        'admin': [
            {
                'uname': 'admin',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ],
        'ordinary_user': [
            {
                'uname': 'userA',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userB',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userC',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userD',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'userE',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
        ]
    },
    'collegeerp': {
        'admin':[
            {
                'uname': 'admin',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ],
        'teacher':[
            {
                'uname': 'teacherA',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'teacherB',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'teacherC',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ],
        'student':[
            {
                'uname': 'studentA',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'studentB',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'studentC',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'studentD',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'studentE',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            },
            {
                'uname': 'studentF',
                'pwd': os.getenv('BACALARM_TEST_PASSWORD', 'change-me')
            }
        ]
    }
}

URL_SET_MAX_PER_USER = 200
URL_SAMPLE = 5
WEB_ELEMENT_CRAWLING_MAX_TIME_PER_URL = 3600
