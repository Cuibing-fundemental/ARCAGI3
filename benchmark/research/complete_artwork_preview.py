"""Resume the artwork preview and run exactly stages two and three."""
from pathlib import Path
import json,os,signal,subprocess,sys,time
import httpx
from pipeline_new.common import read_json,write_json
from pipeline_new.store import Store
root=Path.cwd();state_path=root/'.local/artwork_preview_state.json';store=Store(root/'.local')
if len(sys.argv)==1:
    with (root/'.local/artwork_completion_driver.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-B',__file__,'drive'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'driver_pid':process.pid}));sys.exit()
s=read_json(state_path)
assert not [t for p in store.projects() for t in store.tasks(p['id']) if t['status'] in {'running','queued','cancelling'}]
pid=s['server_pid'];command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert 'pipeline_new.cli serve --host 127.0.0.1 --port 8817' in command
os.kill(pid,signal.SIGTERM)
for _ in range(100):
    try:httpx.get('http://127.0.0.1:8817/api/meta',timeout=.2,trust_env=False);time.sleep(.1)
    except httpx.HTTPError:break
with (root/'.local/webui-server.log').open('a') as log:
    server=subprocess.Popen([sys.executable,'-B','-m','pipeline_new.cli','serve','--host','127.0.0.1','--port','8817'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(100):
    try:httpx.get('http://127.0.0.1:8817/api/meta',timeout=1,trust_env=False).raise_for_status();break
    except httpx.HTTPError:time.sleep(.1)
s['server_pid']=server.pid;s['status']='resuming';write_json(state_path,s)
t=store.task(s['tasks'][-1]['id']);assert t['stage']==2 and t['status'] in {'cancelled','failed','interrupted'}
work=Path(t['attempts'][-1]['directory'])/'work'
feedback='''Continue the preserved original-map artwork preview through stage 2. Acceptance was corrected after the previous pause. Re-read the CURRENT stage2 prompt, templates/rule_cases.json and contracts. Migrate rule_cases to pipeline-new/rule-cases/v2 and provide meaning-based transition/invariant/observation verification. The LS20 actions rule explicitly permits ONLY directional IDs 1,2,3,4, not 5 or 6; assert this vocabulary. Fog visibility is an observation: serialize actual visible information and contrast checked values, do not invent fog events. Preserve useful game logic and all seven reference_maps with original coordinates, initial attributes, goals and visual instances. Preserve the exact logical identity mappings in stage1/visual_assets.json. Do not redesign or simplify the reference maps. Do not revisit original source. Repair actual implementation/expectation disagreements according to extracted rules, not test-label requirements. Run the current check and finish. Stage 3 will separately render all seven original maps using extracted assets.'''
with (work/'review_feedback.txt').open('a') as file:file.write('\n\n'+feedback)
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=40,trust_env=False) as client:
    response=client.post('/api/tasks/'+t['id']+'/resume',json={});response.raise_for_status()
    current=t['id'];s=read_json(state_path);s['status']='running';s.setdefault('continuations',[]).append({'task_id':current,'at':time.time(),'reason':'User requested completion through stage 3 and visual inspection'});write_json(state_path,s)
    for stage in (2,3):
        if stage==3:
            s=read_json(state_path);response=client.post('/api/projects/'+s['project_id']+'/tasks',json={'stage':3,'continuous':False,'profiles':s['profiles'],'budget':s['budget']});response.raise_for_status();current=response.json()['id'];s['tasks'].append({'stage':3,'id':current});write_json(state_path,s)
        print(json.dumps({'stage':stage,'task_id':current}),flush=True)
        while store.task(current)['status'] not in {'complete','failed','cancelled','interrupted'}:time.sleep(3)
        task=store.task(current);print(json.dumps({'stage':stage,'status':task['status'],'error':task.get('error')}),flush=True)
        if task['status']!='complete':s=read_json(state_path);s['status']=task['status'];write_json(state_path,s);sys.exit(1)
s=read_json(state_path);s['status']='complete';s['completed_at']=time.time();write_json(state_path,s)
assert set(store.heads(s['project_id']))=={'1','2','3'}
print('Stages 1-3 complete.',flush=True)
