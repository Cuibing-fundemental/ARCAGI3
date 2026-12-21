import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import time
import httpx
from pipeline_new.common import write_json
from pipeline_new.store import Store

root=Path.cwd()
state_path=root/'.local/run_1_to_5_state.json'
previous=json.loads(state_path.read_text())
if previous['status']=='running': raise RuntimeError('A coordinator is already active')
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
shutil.copy2(state_path,root/'.local'/f'run_1_to_5_previous_{stamp}.json')
config=json.loads((root/'.local/run_1_to_5_config.json').read_text())
assert config['stages']==[2,3,4,5]
assert config['budget']['max_output_tokens']==65536
log_path=root/'.local'/f'run_2_to_5_{stamp}.log'
with log_path.open('a') as log:
    process=subprocess.Popen([sys.executable,'-B',str(root/'.local/run_1_to_5.py')],cwd=root,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
write_json(root/'.local/run_2_to_5_coordinator.json',{'pid':process.pid,'log':str(log_path),'stages':[2,3,4,5],'max_output_tokens':65536})
with httpx.Client(base_url='http://127.0.0.1:8817',timeout=10,trust_env=False) as client:
    for _ in range(75):
        if process.poll() is not None:
            raise RuntimeError('Coordinator exited: '+log_path.read_text()[-3000:])
        state=json.loads(state_path.read_text())
        if state.get('status')=='running' and state.get('tasks') and state['tasks'][0]['stage']==2:
            task=client.get('/api/tasks/'+state['tasks'][0]['task_id']).json()
            assert task['budget']['max_output_tokens']==65536
            if task['status'] in {'failed','cancelled','interrupted'}:
                raise RuntimeError(task.get('error'))
            print(json.dumps({'event':'background_run_started','task_id':task['id'],'stage':task['stage'],
                'status':task['status'],'output_cap':task['budget']['max_output_tokens'],
                'coordinator_pid':process.pid,'log':str(log_path),'automatic_stages':[2,3,4,5]}),flush=True)
            break
        time.sleep(0.2)
    else: raise RuntimeError('Coordinator did not publish a stage-2 task')
