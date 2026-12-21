import json
from collections import Counter
from pathlib import Path
from pipeline_new.store import Store

store = Store()
run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task = store.task(run['tasks'][-1]['task_id'])
print(json.dumps({key: task.get(key) for key in ('id', 'stage', 'status', 'usage')}))
if task.get('error'):
    print(task['error'][-1600:])
with store.connect() as connection:
    rows = connection.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data, '$.kind') IN ('tool_error','check_passed','stage_complete','runtime_progress','tool_result') ORDER BY id DESC LIMIT 3", (task['id'],)).fetchall()
for row in reversed(rows):
    event = json.loads(row[0])
    if 'error' in event:
        event['error'] = event['error'][-700:]
    print(json.dumps(event)[:900])
if task['attempts']:
    work = Path(task['attempts'][-1]['directory']) / 'work'
    print(json.dumps({'work': str(work)}))
    if (work / 'search_results.json').exists():
        results = json.loads((work / 'search_results.json').read_text())['results']
        print(json.dumps({'search_counts': dict(Counter(row['status'] for row in results)), 'levels': len(results)}))
