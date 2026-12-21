"""Resume the same rendering task after a diagnostics-only runtime update."""
from pathlib import Path
import json,subprocess,sys,time
import httpx
from pipeline_new.common import read_json,write_json,file_hash
from pipeline_new.store import Store

root=Path.cwd();path=root/'.local/reference_contract_run_state.json';store=Store()
if len(sys.argv)==1:
    with (root/'.local/reference_contract_run.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-B',__file__,'drive'],stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'driver_pid':process.pid}));raise SystemExit()
run=read_json(path);task=store.task(run['tasks'][-1]['id'])
assert task['stage']==3 and task['status']=='cancelled'
assert not [t for t in store.tasks(run['project_id']) if t['status'] in {'running','queued','cancelling'}]
assert all(store.heads(run['project_id'])[str(stage)]['status']=='complete' for stage in (1,2))
run.setdefault('implementation_revisions',[]).append({'at':time.time(),'previous_manifest':run['manifest'],
    'reason':'Diagnostics-only grouping of palette differences; acceptance predicates unchanged',
    'diagnostics_only':True})
run['manifest']={p.relative_to(root).as_posix():file_hash(p) for name in ('pipeline_new','prompts','templates','docs')
                 for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
run.setdefault('stage_three_resumes',[]).append({'at':time.time(),'task_id':task['id'],'reason':'Improved generic pixel diagnostics'})
run['status']='running';write_json(path,run)
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=45,trust_env=False) as client:
    response=client.post('/api/tasks/'+task['id']+'/resume',json={});response.raise_for_status()
print(json.dumps({'resumed_stage':3,'task_id':task['id']}),flush=True)
while store.task(task['id'])['status'] not in {'complete','failed','cancelled','interrupted'}:
    time.sleep(3)
task=store.task(task['id']);run=read_json(path);run['status']=task['status']
if task['status']=='complete':
    assert all(store.heads(run['project_id'])[str(stage)]['status']=='complete' for stage in (1,2,3))
    assert not [name for name,value in run['manifest'].items() if file_hash(root/name)!=value]
    run['completed_at']=time.time()
else:run['error']=task.get('error')
write_json(path,run)
print(json.dumps({'stage':3,'status':task['status'],'error':task.get('error')}),flush=True)
