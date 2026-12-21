import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import httpx
from pipeline_new.common import write_json
from pipeline_new.store import Store

root=Path.cwd()
store=Store()
state_path=root/'.local/run_1_to_5_state.json'
state=json.loads(state_path.read_text())
task_id=state['tasks'][-1]['task_id']
with httpx.Client(base_url='http://127.0.0.1:8817',timeout=15,trust_env=False) as client:
    task=client.get('/api/tasks/'+task_id).json()
    if task['status'] in {'running','queued','cancelling'}:
        response=client.post('/api/tasks/'+task_id+'/cancel',headers={'X-Workbench':'1'},json={})
        response.raise_for_status()
        task=response.json()
        print(json.dumps({'event':'stopped_old_worker_for_budget_change','status':task['status']}))
    updated_budget={**task['budget'],'max_output_tokens':65536}
    store.update_task(task_id,budget=updated_budget)
    store.event(task_id,'budget_updated',max_output_tokens=65536,reason='User requested output limit update; consumed usage preserved')
    config_path=root/'.local/run_1_to_5_config.json'
    config=json.loads(config_path.read_text())
    config['budget']['max_output_tokens']=65536
    write_json(config_path,config)
    print(json.dumps({'event':'task_budget_updated','task_id':task_id,'status':task['status'],'budget':updated_budget,'error':task.get('error')}))
# The previous coordinator stops on the failed/cancelled task. Restart only the idle service.
pid=159048
cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
if '-m pipeline_new.cli serve --host 127.0.0.1 --port 8817' not in cmdline:
    raise RuntimeError('Service identity changed; refusing to signal it')
os.kill(pid,signal.SIGTERM)
for _ in range(100):
    if not Path(f'/proc/{pid}').exists(): break
    time.sleep(0.1)
else: raise RuntimeError('Old service did not terminate')
with (root/'.local/webui-server.log').open('a') as log:
    process=subprocess.Popen([sys.executable,'-B','-m','pipeline_new.cli','serve','--host','127.0.0.1','--port','8817'],
        cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(100):
    try:
        response=httpx.get('http://127.0.0.1:8817/api/meta',timeout=2,trust_env=False)
        response.raise_for_status()
        value=response.json()['default_budget']['max_output_tokens']
        if value!=65536: raise RuntimeError('Restarted service returned the wrong output limit')
        print(json.dumps({'event':'service_restarted','pid':process.pid,'max_output_tokens':value}))
        break
    except httpx.HTTPError:
        if process.poll() is not None: raise RuntimeError('New service exited')
        time.sleep(0.1)
else: raise RuntimeError('Service is not responding')
