import json
from pathlib import Path
import httpx
from pipeline_new.store import Store
state_path=Path('.local/run_1_to_5_state.json')
state=json.loads(state_path.read_text())
print('RUN',json.dumps(state,ensure_ascii=True))
store=Store()
for item in state['tasks']:
    task=store.task(item['task_id'])
    print('TASK',json.dumps({k:task.get(k) for k in ('id','stage','status','created_at','completed_at','error','usage','attempts')},ensure_ascii=True))
    with store.connect() as con:
        rows=con.execute('SELECT data FROM events WHERE task_id=? ORDER BY id DESC LIMIT 12',(task['id'],)).fetchall()
    for row in reversed(rows):
        event=json.loads(row[0])
        if event['kind'] in {'check_passed','check_failed','task_failed','stage_complete','task_complete','tool_error','budget_exhausted'}:
            print('EVENT',json.dumps(event,ensure_ascii=True))
print('HEADS',json.dumps(store.heads(state['project_id']),ensure_ascii=True))
try:
    response=httpx.get('http://127.0.0.1:8817/api/meta',timeout=5,trust_env=False)
    print('SERVICE',response.status_code)
except httpx.HTTPError as exc:
    print('SERVICE',type(exc).__name__)
