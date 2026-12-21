import json,sqlite3
from pathlib import Path
state=json.loads(Path('.local/run_1_to_5_state.json').read_text())
task_id=state['tasks'][-1]['task_id']
con=sqlite3.connect('.local/workbench.sqlite3')
rows=con.execute('SELECT data FROM events WHERE task_id=? ORDER BY id DESC LIMIT 55',(task_id,)).fetchall()
for row in reversed(rows):
    event=json.loads(row[0])
    if event['kind'] not in {'api_request','api_response','dsh_status','dsh_event'}:
        print(json.dumps(event))
