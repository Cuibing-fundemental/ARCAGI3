import json,sys
from pathlib import Path
import httpx
from pipeline_new.common import write_json
path=Path('.local/flash_1_to_5_state.json');state=json.loads(path.read_text());stage=int(sys.argv[1]);feedback=Path(sys.argv[2]).read_text()
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=30,trust_env=False) as c:
 r=c.post('/api/projects/'+state['project_id']+'/tasks',json={'stage':stage,'profiles':state['profiles'],'budget':state['budget'],'review_feedback':feedback});r.raise_for_status();t=r.json()
state['tasks'].append({'stage':stage,'task_id':t['id']});write_json(path,state);print(json.dumps({'id':t['id'],'stage':stage,'status':t['status']}))
