import json
import httpx
from pathlib import Path
config = json.loads(Path('.local/run_1_to_5_config.json').read_text())
with httpx.Client(base_url='http://127.0.0.1:8817', timeout=45, trust_env=False) as client:
    response = client.post('/api/profiles/' + config['profiles']['1'] + '/test', headers={'X-Workbench':'1'}, json={})
    print(json.dumps({'status_code':response.status_code,'result':response.json()}))
