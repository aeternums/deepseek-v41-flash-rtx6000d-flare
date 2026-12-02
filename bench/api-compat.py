import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

base, output = sys.argv[1:]
assert base in ('http://127.0.0.1:18020', 'http://127.0.0.1:18021')
with urllib.request.urlopen(base + '/v1/models', timeout=5) as response:
    model = json.load(response)['data'][0]['id']
schema = {'type': 'object', 'properties': {'answer': {'type': 'integer'}},
          'required': ['answer'], 'additionalProperties': False}
tool = {'type': 'function', 'function': {'name': 'echo', 'description': 'Return a supplied value.',
        'parameters': {'type': 'object', 'properties': {'value': {'type': 'string'}},
                       'required': ['value'], 'additionalProperties': False}}}
cases = [
    ('top_p', {'top_p': 0.9}),
    ('top_k_min_p', {'top_k': 20, 'min_p': 0.1}),
    ('penalties', {'presence_penalty': 0.2, 'frequency_penalty': 0.2}),
    ('json_schema', {'response_format': {'type': 'json_schema', 'json_schema': {
        'name': 'answer', 'strict': True, 'schema': schema}}}),
    ('forced_tool', {'tools': [tool], 'tool_choice': {'type': 'function', 'function': {'name': 'echo'}}}),
]
rows = []
for name, extra in cases:
    prompt = 'Compute 19 times 17. Return only the integer result.'
    if name == 'json_schema':
        prompt = 'Compute 19 times 17. Return JSON with integer key answer.'
    elif name == 'forced_tool':
        prompt = 'Call echo with value "probe-913".'
    payload = dict(model=model, messages=[{'role': 'user', 'content': prompt}],
                   temperature=0.2, seed=913, max_tokens=128,
                   chat_template_kwargs={'thinking': False} if base.endswith(':18020')
                   else {'enable_thinking': False}, **extra)
    row = {'case': name}
    request = urllib.request.Request(base + '/v1/chat/completions', json.dumps(payload).encode(),
                                     {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
        message = result['choices'][0]['message']
        if name == 'json_schema':
            assert json.loads(message['content']) == {'answer': 323}, message
        elif name == 'forced_tool':
            call = message['tool_calls'][0]['function']
            assert call['name'] == 'echo' and json.loads(call['arguments'])['value'] == 'probe-913', message
        else:
            assert '323' in message.get('content', ''), message
        row.update(status='passed', usage=result.get('usage'))
    except Exception as error:
        row.update(status='failed', error=f'{type(error).__name__}: {error}')
        if isinstance(error, urllib.error.HTTPError):
            row.update(http_status=error.code, body=error.read(4096).decode(errors='replace'))
    rows.append(row)
    Path(output).write_text(json.dumps(rows, indent=2))
print(json.dumps(rows))
