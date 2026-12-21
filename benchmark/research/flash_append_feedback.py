import json
import sys
from pathlib import Path
import httpx
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task_id = run['tasks'][-1]['task_id']
with httpx.Client(base_url='http://127.0.0.1:8817', headers={'X-Workbench': '1'}, timeout=30, trust_env=False) as client:
    response = client.post('/api/tasks/' + task_id + '/cancel')
    response.raise_for_status()
    task = Store().task(task_id)
    work = Path(task['attempts'][-1]['directory']) / 'work'
    with (work / 'review_feedback.txt').open('a') as file:
        file.write('\n\n' + Path(sys.argv[1]).read_text())
    response = client.post('/api/tasks/' + task_id + '/resume', json={})
    response.raise_for_status()
print(json.dumps({'id': task_id, 'status': response.json()['status']}))
