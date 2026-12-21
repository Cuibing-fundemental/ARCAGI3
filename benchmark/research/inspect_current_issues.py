import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
from pipeline_new.store import Store
state=json.loads(Path('.local/run_1_to_5_state.json').read_text())
store=Store()
task=store.task(state['tasks'][-1]['task_id'])
print('NOW',datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))
with store.connect() as con:
    rows=con.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data, '$.kind') IN ('tool_error','check_failed','check_passed','api_request_failed','budget_exhausted') ORDER BY id DESC LIMIT 8",(task['id'],)).fetchall()
for row in rows:
    data=json.loads(row[0])
    for key in ('content','error'):
        if key in data: data[key]=str(data[key])[-1800:]
    print('ISSUE',json.dumps(data))
if task.get('attempts'):
    work=Path(task['attempts'][-1]['directory'])/'work'
    print('FILES',json.dumps([{'name':p.relative_to(work).as_posix(),'bytes':p.stat().st_size} for p in work.rglob('*') if p.is_file() and '__pycache__' not in p.parts]))
    context=json.loads((work.parent/'context.json').read_text())
    print('CONTEXT',json.dumps({'has_source_root':'source_root' in context,'has_source_manifest':'source_manifest' in context,'max_seconds':task['budget']['max_seconds']}))
head=store.heads(state['project_id'])['1']
for name in ('core_rules.json','additional_rules.json'):
    for rule in json.loads((Path(head['directory'])/name).read_text())['rules']:
        if rule['status']!='supported': print('UNRESOLVED',json.dumps(rule))
