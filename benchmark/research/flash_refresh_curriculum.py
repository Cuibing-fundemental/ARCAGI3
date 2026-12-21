import json
from pathlib import Path
import httpx
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
head = Store().heads(run['project_id'])['4']
content = (Path(head['directory']) / 'curriculum.json').read_text()
with httpx.Client(base_url='http://127.0.0.1:8817', headers={'X-Workbench': '1'}, timeout=150, trust_env=False) as client:
    response = client.post('/api/projects/' + run['project_id'] + '/revision', json={'stage': 4, 'name': 'curriculum.json', 'content': content})
    response.raise_for_status()
    print(json.dumps({'stage': 4, 'status': response.json()['4']['status'], 'content_changed': False}))
