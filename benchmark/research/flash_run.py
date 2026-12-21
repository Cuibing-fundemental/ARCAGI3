import json
from pathlib import Path
import subprocess
import sys
import time
import httpx
from pipeline_new.secrets import Credentials
from pipeline_new.common import write_json
from pipeline_new.store import Store

root = Path.cwd()
base = 'http://127.0.0.1:8817'
state_path = root / '.local/flash_1_to_5_state.json'
headers = {'X-Workbench': '1'}
command = sys.argv[1]
store = Store(root / '.local')
if command == 'init':
    credentials = Credentials(store.root)
    old_config = json.loads((root / '.local/run_1_to_5_config.json').read_text())
    old = credentials.get(old_config['profiles']['1'])
    assert old['base_url'] == 'http://console.cfff.fudan.edu.cn/token/v1'
    profile = credentials.save(name='DeepSeek V4 Flash', base_url=old['base_url'], model='deepseek-v4-flash', api_key=old['api_key'])
    try:
        httpx.get(base + '/api/meta', timeout=2, trust_env=False).raise_for_status()
    except httpx.HTTPError:
        with (root / '.local/webui-server.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-B', '-m', 'pipeline_new.cli', 'serve', '--host', '127.0.0.1', '--port', '8817'], cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(100):
            try:
                httpx.get(base + '/api/meta', timeout=2, trust_env=False).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(.1)
    with httpx.Client(base_url=base, headers=headers, timeout=45, trust_env=False) as client:
        response = client.post('/api/profiles/' + profile['id'] + '/test', json={})
        print(json.dumps({'connection_test': response.json()}), flush=True)
        response.raise_for_status()
        response = client.post('/api/projects', json={'name': 'LS20 DeepSeek V4 Flash fresh 2026-11-17'})
        response.raise_for_status()
        project = response.json()
    state = {'project_id': project['id'], 'model': profile['model'], 'profiles': {str(i): profile['id'] for i in range(1,6)}, 'budget': old_config['budget'], 'tasks': [], 'completed_stages': []}
    write_json(state_path, state)
    print(json.dumps(state))
elif command == 'start':
    state = json.loads(state_path.read_text())
    stage = int(sys.argv[2])
    with httpx.Client(base_url=base, headers=headers, timeout=30, trust_env=False) as client:
        response = client.post('/api/projects/' + state['project_id'] + '/tasks', json={'stage': stage, 'continuous': False, 'profiles': state['profiles'], 'budget': state['budget']})
        response.raise_for_status()
        task = response.json()
    state['tasks'].append({'stage': stage, 'task_id': task['id']})
    write_json(state_path, state)
    print(json.dumps(task))
elif command == 'status':
    state = json.loads(state_path.read_text())
    for item in state['tasks'][-1:]:
        task = store.task(item['task_id'])
        print(json.dumps({k: task.get(k) for k in ['id','stage','status','usage','error','attempts']}))
    if state['tasks']:
        task_id = state['tasks'][-1]['task_id']
        events = []
        cursor = 0
        while rows := store.events(task_id, cursor):
            events.extend(rows)
            cursor = rows[-1]['id']
        for event in [e for e in events if e['kind'] in {'api_request','api_response','api_request_failed','check_passed','check_failed','tool_error','task_failed','stage_complete'}][-8:]:
            print(json.dumps(event)[:6000])


