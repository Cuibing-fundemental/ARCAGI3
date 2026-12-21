import json
from pathlib import Path
import httpx
state=json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task_id=state['tasks'][-1]['task_id']
with httpx.Client(base_url='http://127.0.0.1:8817', headers={'X-Workbench':'1'}, timeout=30, trust_env=False) as c:
    r=c.post('/api/tasks/'+task_id+'/cancel'); r.raise_for_status()
    r=c.post('/api/tasks/'+task_id+'/resume',json={}); r.raise_for_status()
    print(json.dumps({'task_id':task_id,'status':r.json()['status'],'reason':'Apply verified model transport fixes while preserving generated work'}))
