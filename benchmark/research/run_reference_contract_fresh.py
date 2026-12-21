"""Fresh, bounded stages 1-3 run with frozen implementation and no review injections."""
from pathlib import Path
import json,os,signal,subprocess,sys,time
import httpx
from pipeline_new.common import read_json,write_json,file_hash
from pipeline_new.store import Store
root=Path.cwd();state_path=root/'.local/reference_contract_run_state.json';store=Store(root/'.local');base='http://127.0.0.1:8817'
if len(sys.argv)==1:
    assert not state_path.exists(),'A fresh run state already exists'
    with (root/'.local/reference_contract_run.log').open('a') as log:
        driver=subprocess.Popen([sys.executable,'-B',__file__,'drive'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'driver_pid':driver.pid}));sys.exit()
assert not [t for p in store.projects() for t in store.tasks(p['id']) if t['status'] in {'running','queued','cancelling'}]
prior=root/'.local/reference_contract_run_attempt1_state.json';old=read_json(prior if prior.exists() else root/'.local/artwork_preview_state.json');old_project=store.project(old['project_id']);pid=old['server_pid']
cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert 'pipeline_new.cli serve --host 127.0.0.1 --port 8817' in cmdline
os.kill(pid,signal.SIGTERM)
for _ in range(100):
    try:httpx.get(base+'/api/meta',timeout=.2,trust_env=False);time.sleep(.1)
    except httpx.HTTPError:break
with (root/'.local/webui-server.log').open('a') as log:
    server=subprocess.Popen([sys.executable,'-B','-m','pipeline_new.cli','serve','--host','127.0.0.1','--port','8817'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(100):
    try:httpx.get(base+'/api/meta',timeout=1,trust_env=False).raise_for_status();break
    except httpx.HTTPError:time.sleep(.1)
with httpx.Client(base_url=base,headers={'X-Workbench':'1'},timeout=45,trust_env=False) as client:
    response=client.post('/api/projects',json={'name':'Fresh source presentation contract regression','game_id':old_project['game_id'],'source_path':old_project['original_source_path'],'reference_preview':True});response.raise_for_status();project=response.json();assert project['contract_version']==4
    state={'project_id':project['id'],'model':old['model'],'profiles':old['profiles'],'stage_limit':3,'tasks':[],
           'budget':{**old['budget'],'max_requests':600,'max_seconds':7200,'max_output_tokens':16384,'total_seconds':36000},
           'status':'running','started_at':time.time(),'server_pid':server.pid,'manual_interventions':[],'preparatory_attempt':'reference_contract_run_attempt1_state.json' if prior.exists() else None,
           'manifest':{p.relative_to(root).as_posix():file_hash(p) for name in ('pipeline_new','prompts','templates','docs') for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
    write_json(state_path,state)
    for stage in (1,2,3):
        state=read_json(state_path)
        assert not [name for name,value in state['manifest'].items() if file_hash(root/name)!=value], 'Implementation changed during the fresh run'
        response=client.post('/api/projects/'+state['project_id']+'/tasks',json={'stage':stage,'continuous':False,'profiles':state['profiles'],'budget':state['budget']});response.raise_for_status();task=response.json()
        state['tasks'].append({'stage':stage,'id':task['id']});write_json(state_path,state);print(json.dumps({'stage':stage,'task_id':task['id']}),flush=True)
        while store.task(task['id'])['status'] not in {'complete','failed','cancelled','interrupted'}:time.sleep(3)
        task=store.task(task['id']);print(json.dumps({'stage':stage,'status':task['status'],'error':task.get('error')}),flush=True)
        if task['status']!='complete':state=read_json(state_path);state['status']=task['status'];write_json(state_path,state);sys.exit(1)
state=read_json(state_path);assert set(store.heads(state['project_id']))=={'1','2','3'}
state['status']='complete';state['completed_at']=time.time();write_json(state_path,state);print('Fresh stages 1-3 complete.',flush=True)

