import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import httpx
root = Path.cwd()
base = 'http://127.0.0.1:8817'
with httpx.Client(base_url=base, timeout=10, trust_env=False) as client:
    projects = client.get('/api/projects').json()
    data = client.get('/api/projects/' + projects[0]['id']).json()
    active = [t['id'] for t in data['tasks'] if t['status'] in {'queued','running','cancelling'}]
    if active:
        raise RuntimeError('Active tasks must finish or be cancelled before restart: ' + str(active))
    latest = data['tasks'][0]
    config = {'project_id': data['id'], 'profiles': latest['profiles'], 'budget': latest['budget'], 'stages': [1,2,3,4,5]}
    (root / '.local/run_1_to_5_config.json').write_text(json.dumps(config, indent=2))
pid = 150416
cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
if 'pipeline-new serve --port 8817' not in cmdline:
    raise RuntimeError('Service process identity changed; refusing to signal it')
os.kill(pid, signal.SIGTERM)
for _ in range(100):
    if not Path(f'/proc/{pid}').exists():
        break
    time.sleep(0.1)
else:
    raise RuntimeError('Old service did not terminate')
with (root / '.local/webui-server.log').open('a') as log:
    process = subprocess.Popen([sys.executable, '-B', '-m', 'pipeline_new.cli', 'serve', '--host', '127.0.0.1', '--port', '8817'],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(100):
    try:
        response = httpx.get(base + '/api/meta', timeout=2, trust_env=False)
        response.raise_for_status()
        print(json.dumps({'status':'restarted','pid':process.pid,'url':base,'data_root':response.json()['data_root'],'config':config}), flush=True)
        break
    except httpx.HTTPError:
        if process.poll() is not None:
            raise RuntimeError('New service exited; inspect the server log')
        time.sleep(0.1)
else:
    raise RuntimeError('Restarted service is not responding')
