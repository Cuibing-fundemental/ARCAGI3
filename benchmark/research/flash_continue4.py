import json,time
from pathlib import Path
import httpx
from pipeline_new.common import write_json
path=Path('.local/flash_1_to_5_state.json');s=json.loads(path.read_text());prior=next(x for x in reversed(s['tasks']) if x['stage']==4)
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=30,trust_env=False) as c:
 for _ in range(40):
  t=c.get('/api/tasks/'+s['tasks'][-1]['task_id']).json()
  if t['status']=='complete':break
  assert t['status']=='running',t['status'];time.sleep(.5)
 else:raise RuntimeError('Adapter review has not finished')
 old=c.get('/api/tasks/'+prior['task_id']).json()
 if old['status']=='complete':
  r=c.post('/api/projects/'+s['project_id']+'/tasks',json={'stage':4,'profiles':s['profiles'],'budget':s['budget'],'review_feedback':'Revalidate the existing curriculum after the ARC adapter correction. Preserve correct teaching stages and ensure every supported reachable additional logic rule remains covered. Run check and finish.'})
 else:r=c.post('/api/tasks/'+prior['task_id']+'/resume',json={})
 r.raise_for_status();t=r.json();s['tasks'].append({'stage':4,'task_id':t['id'],'resumed':old['status']!='complete'});write_json(path,s);print(json.dumps({'id':t['id'],'stage':4,'status':t['status']}))
