import json
from pathlib import Path
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/flash_1_to_5_state.json').read_text()); t=s.task(state['tasks'][-1]['task_id'])
print(json.dumps({'id':t['id'],'stage':t['stage'],'status':t['status'],'usage':t['usage'],'error':t.get('error')}))
with s.connect() as con:
 rows=con.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data, '$.kind') NOT IN ('dsh_event','dsh_status','api_request','api_response') ORDER BY id DESC LIMIT 4",(t['id'],)).fetchall()
for row in reversed(rows):
 e=json.loads(row[0]); e['content']=e.get('content','')[:500]; print(json.dumps(e))
print(json.dumps({'files':[{ 'name':p.name,'bytes':p.stat().st_size} for p in (Path(t['attempts'][-1]['directory'])/'work').glob('*') if p.is_file()]}))

