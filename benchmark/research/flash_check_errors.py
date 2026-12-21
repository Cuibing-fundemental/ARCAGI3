import json
from pathlib import Path
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/flash_1_to_5_state.json').read_text()); tid=state['tasks'][-1]['task_id']
with s.connect() as c:
 rows=c.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data,'$.tool')='check' AND json_extract(data,'$.kind')='tool_error' ORDER BY id DESC LIMIT 3",(tid,)).fetchall()
for row in reversed(rows):
 e=json.loads(row[0]); print(e['time'],e['error'].splitlines()[-1])
