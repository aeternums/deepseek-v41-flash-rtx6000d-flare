#!/usr/bin/env python3
import json
import urllib.request

BASE = 'http://127.0.0.1:18020'


def get(path, payload=None):
    req = urllib.request.Request(BASE + path, None if payload is None else json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


model = get('/v1/models')['data'][0]
assert model['id'] == 'DeepSeek-V4.1-Flash-1017'
assert model['max_model_len'] == 1048576 and model['flare']['max_concurrency'] == 16
answer = get('/v1/chat/completions', dict(model=model['id'],
    messages=[dict(role='user', content='Compute 17 * 19. Return only the integer.')],
    temperature=1, top_p=1, max_tokens=16, chat_template_kwargs={'enable_thinking': False}))
assert answer['choices'][0]['message']['content'].strip() == '323', answer
metrics = get('/metrics?format=json')
print(json.dumps(dict(status='passed', context=model['max_model_len'], slots=16,
    kv_tokens=metrics['total_pages'] * metrics['page_tokens'], usage=answer['usage']), indent=2))
