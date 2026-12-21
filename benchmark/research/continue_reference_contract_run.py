"""Continue first-stage revalidation after a documented pipeline acceptance correction."""
from pathlib import Path
import json,subprocess,sys,time
import httpx
from pipeline_new.common import read_json,write_json,file_hash
from pipeline_new.store import Store
root=Path.cwd();path=root/'.local/reference_contract_run_state.json';st=Store()
if len(sys.argv)==1:
 with (root/'.local/reference_contract_run.log').open('a') as log:
  p=subprocess.Popen([sys.executable,'-B',__file__,'drive'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print(json.dumps({'driver_pid':p.pid}));raise SystemExit()
s=read_json(path);t=st.task(s['tasks'][-1]['id']);assert t['stage']==1 and t['status']=='cancelled' and not st.heads(s['project_id'])
s.setdefault('implementation_revisions',[]).append({'at':time.time(),'previous_manifest':s['manifest'],'reason':'Independent detection of visibly causal source parameters'})
s['manifest']={p.relative_to(root).as_posix():file_hash(p) for name in ('pipeline_new','prompts','templates','docs') for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts};s['status']='running';write_json(path,s)
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=45,trust_env=False) as c:
 r=c.post('/api/tasks/'+t['id']+'/resume',json={});r.raise_for_status();current=t['id']
 for stage in (1,2,3):
  s=read_json(path);assert not [n for n,v in s['manifest'].items() if file_hash(root/n)!=v]
  if stage>1:
   r=c.post('/api/projects/'+s['project_id']+'/tasks',json={'stage':stage,'continuous':False,'profiles':s['profiles'],'budget':s['budget']});r.raise_for_status();current=r.json()['id'];s['tasks'].append({'stage':stage,'id':current});write_json(path,s)
  print(json.dumps({'stage':stage,'task_id':current}),flush=True)
  while st.task(current)['status'] not in {'complete','failed','cancelled','interrupted'}:time.sleep(3)
  task=st.task(current);print(json.dumps({'stage':stage,'status':task['status'],'error':task.get('error')}),flush=True)
  if task['status']!='complete':s=read_json(path);s['status']=task['status'];write_json(path,s);raise SystemExit(1)
s=read_json(path);s['status']='complete';s['completed_at']=time.time();write_json(path,s);assert set(st.heads(s['project_id']))=={'1','2','3'};print('Reference contract run complete.',flush=True)
