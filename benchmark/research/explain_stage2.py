import json
from pathlib import Path
from collections import Counter
from pipeline_new.store import Store
state=json.loads(Path('.local/run_1_to_5_state.json').read_text())
store=Store()
task=store.task(state['tasks'][-1]['task_id'])
with store.connect() as con:
    rows=con.execute('SELECT data FROM events WHERE task_id=?',(task['id'],)).fetchall()
events=[json.loads(row[0]) for row in rows]
checks=[event for event in events if event['kind']=='tool_error' and event.get('tool')=='check']
print('CHECK_ERRORS',len(checks))
print('UNRESOLVED_CHECK_ERRORS',sum('shape-appearance-mapping' in event.get('error','') for event in checks))
print('FIRST_CHECK_ERROR',json.dumps(checks[0]) if checks else None)
print('CONTEXT_ERRORS',sum(event['kind']=='api_request_failed' and 'ContextWindowExceededError' in event.get('error','') for event in events))
print('CURRENT_TASK',json.dumps({'id':task['id'],'status':task['status'],'usage':task.get('usage',{}),'error':task.get('error')}))
work=Path(task['attempts'][-1]['directory'])/'work'
for name in ('resolve_rule.py','probe_out2.txt'):
    path=work/name
    if path.exists(): print('PROBE',name,path.read_text()[:2000])
