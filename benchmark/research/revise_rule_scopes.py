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
config_path=root/'.local/run_1_to_5_config.json'
config=json.loads(config_path.read_text())
project_id=config['project_id']
with httpx.Client(base_url='http://127.0.0.1:8817',timeout=10,trust_env=False) as client:
    project=client.get('/api/projects/'+project_id).json()
    if any(task['status'] in {'queued','running','cancelling'} for task in project['tasks']):
        raise RuntimeError('Project has active work; refuse to interrupt it')
# Only restart the verified idle workbench process.
pid=167548
cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
if '-m pipeline_new.cli serve --host 127.0.0.1 --port 8817' not in cmdline:
    raise RuntimeError('Workbench process identity changed')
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
        assert response.json()['default_budget']['max_output_tokens']==65536
        break
    except httpx.HTTPError:
        if process.poll() is not None: raise RuntimeError('New service exited')
        time.sleep(0.1)
else: raise RuntimeError('Restarted service is not responding')
head=store.heads(project_id)['1']
package=json.loads((Path(head['directory'])/'additional_rules.json').read_text())
presentation_ids={'shape-appearance-mapping','wrong-pad-flash','life-loss-flash','tutorial-hint-rings'}
for rule in package['rules']:
    rule['scope']='presentation' if rule['id'] in presentation_ids else 'logic'
    if rule['id']=='shape-appearance-mapping':
        rule.update(status='supported',state_changes=[],
            description='Render six logical shape identities, four color identities and four rotation identities consistently for the player and target previews. Choose clear distinguishable symbols; original pixel-art reproduction is not required.',
            condition='When rendering player configuration or a target configuration preview.',
            boundary_cases=['Equal logical identities use equal visual encodings for the player and targets.',
                            'Shape, color and rotation must remain distinguishable wherever they affect matching.',
                            'Rendering does not change game state or emit Domain rule events.'])
with httpx.Client(base_url='http://127.0.0.1:8817',timeout=150,trust_env=False) as client:
    response=client.post('/api/projects/'+project_id+'/revision',headers={'X-Workbench':'1'},
        json={'stage':1,'name':'additional_rules.json','content':json.dumps(package)})
    response.raise_for_status()
    revised=response.json()['1']
    check=json.loads((Path(revised['directory'])/'check_result.json').read_text())
    assert check['unresolved_rules']==[]
    assert set(check['presentation_rules'])==presentation_ids
    print(json.dumps({'event':'rules_revised','service_pid':process.pid,'directory':revised['directory'],'check':check}),flush=True)
config['budget']['max_output_tokens']=65536
config['stages']=[2,3,4,5]
write_json(config_path,config)
