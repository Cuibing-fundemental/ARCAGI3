import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

root = Path.cwd()
base = 'http://127.0.0.1:8817'
with httpx.Client(base_url=base, timeout=10, trust_env=False) as client:
    projects = client.get('/api/projects').json()
    for project in projects:
        tasks = client.get('/api/projects/' + project['id']).json()['tasks']
        assert not any(task['status'] in {'running', 'queued', 'cancelling'} for task in tasks), 'Active tasks prevent restart'
pids = []
for path in Path('/proc').iterdir():
    if not path.name.isdigit():
        continue
    try:
        args = (path / 'cmdline').read_bytes().split(b'\0')
    except OSError:
        continue
    if b'pipeline_new.cli' in args and b'8817' in args:
        pids.append(int(path.name))
assert len(pids) == 1, pids
os.kill(pids[0], signal.SIGTERM)
for _ in range(100):
    if not Path('/proc/' + str(pids[0])).exists():
        break
    time.sleep(0.1)
with (root / '.local/webui-server.log').open('a') as log:
    process = subprocess.Popen([sys.executable, '-B', '-m', 'pipeline_new.cli', 'serve', '--host', '0.0.0.0', '--port', '8817'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(100):
    try:
        httpx.get(base + '/api/meta', timeout=2, trust_env=False).raise_for_status()
        break
    except httpx.HTTPError:
        time.sleep(0.1)
else:
    raise RuntimeError('WebUI did not start')
print(json.dumps({'pid': process.pid, 'port': 8817, 'status': 'ready'}))
