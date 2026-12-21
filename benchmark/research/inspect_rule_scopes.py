import json
from pathlib import Path
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/run_1_to_5_state.json').read_text()); task=s.task(state['tasks'][-1]['task_id'])
print(json.dumps({'status':task['status'],'id':task['id'],'budget':task['budget'],'attempt':task['attempts'][-1]}))
head=s.heads(state['project_id'])['1']
for name in ('core_rules.json','additional_rules.json'):
 data=json.loads((Path(head['directory'])/name).read_text())
 for r in data['rules']: print(json.dumps({k:r.get(k) for k in ('id','description','state_changes','status','dependencies')}))
