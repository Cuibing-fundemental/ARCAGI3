import json
from pathlib import Path
import httpx

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
review = json.loads(Path('.local/flash_candidate_review_state.json').read_text())
work = Path(review['work'])
results = json.loads((work / 'search_results.json').read_text())['results']
assert len(results) == 15 and all(row['status'] == 'candidate' for row in results)
with httpx.Client(base_url='http://127.0.0.1:8817', headers={'X-Workbench': '1'}, timeout=150, trust_env=False) as client:
    response = client.post('/api/tasks/' + run['tasks'][-1]['task_id'] + '/cancel')
    response.raise_for_status()
    response = client.post('/api/projects/' + run['project_id'] + '/revision',
        json={'stage': 5, 'name': 'campaigns.json', 'content': (work / 'campaigns.json').read_text()})
    response.raise_for_status()
    head = response.json()['5']
    print(json.dumps({'stage': 5, 'status': head['status'], 'origin': head['origin'], 'directory': head['directory']}))
