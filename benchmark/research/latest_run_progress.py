import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
import httpx
from pipeline_new.store import Store
store=Store()
state=json.loads(Path('.local/run_1_to_5_state.json').read_text())
print('NOW',datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))
print('RUN',json.dumps(state,ensure_ascii=True))
for item in state['tasks']:
    task=store.task(item['task_id'])
    print('TASK',json.dumps({k:task.get(k) for k in ('id','stage','status','created_at','completed_at','error','usage')},ensure_ascii=True))
    with store.connect() as con:
        rows=con.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data, '$.kind') IN ('check_passed','check_failed','tool_error','task_failed','budget_exhausted','stage_complete','api_request_failed') ORDER BY id DESC LIMIT 5",(task['id'],)).fetchall()
    for row in reversed(rows):
        event=json.loads(row[0])
        if 'error' in event: event['error']=event['error'][-2000:]
        print('EVENT',json.dumps(event,ensure_ascii=True))
    if task.get('attempts'):
        work=Path(task['attempts'][-1]['directory'])/'work'
        print('FILES',json.dumps([{'name':p.name,'bytes':p.stat().st_size} for p in work.iterdir() if p.is_file()]))
heads=store.heads(state['project_id'])
for number,head in heads.items():
    print('HEAD',json.dumps({'stage':number,'status':head['status'],'published_at':head['published_at'],'origin':head['origin']}))
    check=Path(head['directory'])/'check_result.json'
    if number!='1' and check.exists(): print('CHECK',check.read_text()[:2500])
try:
    response=httpx.get('http://127.0.0.1:8817/api/meta',timeout=5,trust_env=False)
    print('SERVICE',response.status_code)
except httpx.HTTPError as exc:
    print('SERVICE',type(exc).__name__)
