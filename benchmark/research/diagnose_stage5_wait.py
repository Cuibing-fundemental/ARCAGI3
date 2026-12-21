import json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import httpx
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/run_1_to_5_state.json').read_text()); t=s.task(state['tasks'][-1]['task_id'])
print('NOW',datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'))
print('TASK',json.dumps({k:t.get(k) for k in ('id','stage','status','budget','usage','error','attempts')}))
with s.connect() as con:
 rows=con.execute('SELECT data FROM events WHERE task_id=? ORDER BY id DESC LIMIT 18',(t['id'],)).fetchall()
for row in reversed(rows):
 e=json.loads(row[0]); print('EVENT',json.dumps(e)[:2200])
if t.get('attempts'):
 root=Path(t['attempts'][-1]['directory']); print('ATTEMPT',root)
 for p in root.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts:
   stat=p.stat()
   print('FILE',json.dumps({'path':p.relative_to(root).as_posix(),'bytes':stat.st_size,'mtime':datetime.fromtimestamp(stat.st_mtime,timezone.utc).isoformat(timespec='seconds')}))
