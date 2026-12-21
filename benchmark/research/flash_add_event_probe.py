import json
from pathlib import Path
import httpx
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task_id = run['tasks'][-1]['task_id']
with httpx.Client(base_url='http://127.0.0.1:8817', headers={'X-Workbench': '1'}, timeout=30, trust_env=False) as client:
    client.post('/api/tasks/' + task_id + '/cancel').raise_for_status()
    task = Store().task(task_id)
    assert task['status'] == 'cancelled', task['status']
    work = Path(task['attempts'][-1]['directory']) / 'work'
    probe = Path('.local/flash_event_audit.py').read_text()
    start = probe.index("run = json.loads")
    end = probe.index("base = ")
    probe = probe[:start] + "game = load_module(WORK_ROOT / 'game.py').create_game()\n" + probe[end:]
    probe = probe[:probe.index('old_root = ')] + "print(json.dumps(results))\n"
    (work / 'independent_event_probe.py').write_text(probe)
    with (work / 'review_feedback.txt').open('a') as file:
        file.write('\nAn independent executable regression probe is now in work/independent_event_probe.py. Run it through run_python BEFORE finish. Do not edit or bypass its assertions. The current code still excludes conveyor events when the same move consumes a life, and still attributes gate passage by the final endpoint instead of actual pre-reset entry. Fix actual event evaluation; preserve physical transitions. Re-run the independent probe and check.\n')
    response = client.post('/api/tasks/' + task_id + '/resume', json={})
    response.raise_for_status()
print(json.dumps({'id': task_id, 'status': response.json()['status']}))
