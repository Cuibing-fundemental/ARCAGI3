from pathlib import Path
import httpx,json
from pipeline_new.common import read_json,write_json
from pipeline_new.store import Store
p=Path('.local/artwork_preview_state.json'); s=read_json(p);store=Store(Path('.local'));t=store.task(s['tasks'][-1]['id'])
if t['status'] in {'running','queued','cancelling'}:
    with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=40,trust_env=False) as c:
        r=c.post('/api/tasks/'+t['id']+'/cancel');r.raise_for_status()
print(json.dumps({'stage':t['stage'],'task_id':t['id'],'status':store.task(t['id'])['status'],'artifacts_preserved':True}))
