import json
from pathlib import Path
import time
import httpx
from pipeline_new.common import write_json
from pipeline_new.store import Store

root = Path.cwd()
config = json.loads((root / '.local/run_1_to_5_config.json').read_text())
store = Store(root / '.local')
state = {'status':'running', 'project_id':config['project_id'], 'tasks':[], 'completed_stages':[]}
state_path = root / '.local/run_1_to_5_state.json'
write_json(state_path, state)
with httpx.Client(base_url='http://127.0.0.1:8817', timeout=30, trust_env=False) as client:
    for stage in config['stages']:
        response = client.post('/api/projects/' + config['project_id'] + '/tasks', headers={'X-Workbench':'1'},
            json={'stage':stage, 'continuous':False, 'profiles':config['profiles'], 'budget':config['budget']})
        response.raise_for_status()
        task = response.json()
        task_id = task['id']
        state['tasks'].append({'stage':stage, 'task_id':task_id})
        state['current_stage'] = stage
        write_json(state_path, state)
        print(json.dumps({'event':'stage_started','stage':stage,'task_id':task_id}), flush=True)
        cursor = 0
        last_summary = 0
        while True:
            task = client.get('/api/tasks/' + task_id).json()
            for event in store.events(task_id, cursor):
                cursor = event['id']
                if event['kind'] in {'api_response','api_request_failed','check_passed','check_failed','stage_complete','task_failed','budget_exhausted'}:
                    print(json.dumps(event, ensure_ascii=True), flush=True)
            if time.monotonic() - last_summary >= 30:
                print(json.dumps({'event':'progress','stage':stage,'status':task['status'],'usage':task.get('usage',{})}), flush=True)
                last_summary = time.monotonic()
            if task['status'] == 'complete':
                state['completed_stages'].append(stage)
                write_json(state_path, state)
                print(json.dumps({'event':'stage_finished','stage':stage,'task_id':task_id,'usage':task.get('usage',{})}), flush=True)
                break
            if task['status'] in {'failed','cancelled','interrupted'}:
                state.update(status=task['status'], error=task.get('error'))
                write_json(state_path, state)
                print(json.dumps({'event':'run_stopped',**state}), flush=True)
                raise SystemExit(1)
            time.sleep(2)
state['status'] = 'complete'
write_json(state_path, state)
print(json.dumps({'event':'run_complete',**state}), flush=True)
