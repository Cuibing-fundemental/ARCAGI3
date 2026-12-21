"""Run exactly stages 1, 2 and 3 for original-map artwork preview."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import httpx
from pipeline_new.common import read_json, write_json, file_hash
from pipeline_new.store import Store
from pipeline_new.secrets import Credentials

root=Path.cwd(); store=Store(root/'.local'); path=root/'.local/artwork_preview_state.json'
base='http://127.0.0.1:8817'; headers={'X-Workbench':'1'}
mode=sys.argv[1]
if mode=='start':
    assert not path.exists(), 'Preview state already exists'
    active=[t['id'] for p in store.projects() for t in store.tasks(p['id']) if t['status'] in {'running','queued','cancelling'}]
    assert not active, active
    pid=14046
    command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'pipeline_new.cli serve --host 127.0.0.1 --port 8817' in command
    os.kill(pid,signal.SIGTERM)
    for _ in range(100):
        try:
            httpx.get(base+'/api/meta',timeout=.3,trust_env=False)
            time.sleep(.1)
        except httpx.HTTPError:
            break
    with (root/'.local/webui-server.log').open('a') as log:
        service=subprocess.Popen([sys.executable,'-B','-m','pipeline_new.cli','serve','--host','127.0.0.1','--port','8817'],
            cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    for _ in range(100):
        try:
            httpx.get(base+'/api/meta',timeout=1,trust_env=False).raise_for_status();break
        except httpx.HTTPError:time.sleep(.1)
    old=read_json(root/'.local/flash_1_to_5_state.json')
    for profile_id in set(old['profiles'].values()):
        assert Credentials(store.root).get(profile_id)['model']=='deepseek-v4-flash'
    with httpx.Client(base_url=base,headers=headers,timeout=40,trust_env=False) as client:
        response=client.post('/api/projects',json={'name':'LS20 artwork restoration - original maps - stages 1-3','reference_preview':True})
        response.raise_for_status();project=response.json()
    assert project['contract_version']==3 and project['reference_preview']
    state={'project_id':project['id'],'profiles':old['profiles'],'model':'deepseek-v4-flash',
           'budget':{**old['budget'],'max_requests':400,'max_seconds':5400,'check_seconds':180,'teaching_stages':0,'max_repair_rounds':0},
           'tasks':[],'stage_limit':3,'status':'starting','started_at':time.time(),'server_pid':service.pid,
           'manifest':{p.relative_to(root).as_posix():file_hash(p) for name in ['pipeline_new','prompts','templates']
                       for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts}}
    write_json(path,state)
    with (root/'.local/artwork_preview_driver.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-B',__file__,'drive'],cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'project_id':project['id'],'driver_pid':process.pid,'stage_limit':3}),flush=True)
elif mode=='drive':
    for stage in (1,2,3):
        state=read_json(path)
        with httpx.Client(base_url=base,headers=headers,timeout=40,trust_env=False) as client:
            response=client.post('/api/projects/'+state['project_id']+'/tasks',json={
                'stage':stage,'continuous':False,'profiles':state['profiles'],'budget':state['budget']})
            response.raise_for_status();task=response.json()
        state['tasks'].append({'stage':stage,'id':task['id']});state['status']='running';write_json(path,state)
        print(json.dumps({'stage':stage,'task_id':task['id']}),flush=True)
        while True:
            task=store.task(task['id'])
            if task['status'] in {'complete','failed','cancelled','interrupted'}:break
            time.sleep(3)
        if task['status']!='complete':
            state=read_json(path);state['status']=task['status'];write_json(path,state)
            print(json.dumps({'stage':stage,'status':task['status'],'error':task.get('error')}),flush=True)
            sys.exit(1)
    state=read_json(path);state['status']='complete';state['completed_at']=time.time();write_json(path,state)
    assert set(store.heads(state['project_id']))=={'1','2','3'}
    print('Stages 1-3 complete. No curriculum, map generation or search stages were started.',flush=True)
else:
    state=read_json(path);heads=store.heads(state['project_id'])
    output={'project_id':state['project_id'],'status':state['status'],'elapsed_seconds':round(time.time()-state['started_at']),
            'heads':{k:v['status'] for k,v in heads.items()}}
    if state['tasks']:
        task=store.task(state['tasks'][-1]['id']);events=[];cursor=0
        while rows:=store.events(task['id'],cursor):events.extend(rows);cursor=rows[-1]['id']
        output.update(task_id=task['id'],stage=task['stage'],task_status=task['status'],usage=task.get('usage'),error=task.get('error'))
        output['errors']=[{'tool':e.get('tool'),'error':e.get('error','')[-1000:]} for e in events if e['kind']=='tool_error'][-2:]
        output['last_events']=[{k:v for k,v in e.items() if k in {'kind','time','http_status','name'}} for e in events][-3:]
        if task.get('attempts'):output['work']=str(Path(task['attempts'][-1]['directory'])/'work')
    print(json.dumps(output)[:14000],flush=True)
