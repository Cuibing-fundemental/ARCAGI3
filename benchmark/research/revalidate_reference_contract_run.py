"""Revalidate the published extraction after a generic acceptance-contract correction."""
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
s=read_json(path);assert not [t for t in st.tasks(s['project_id']) if t['status'] in {'running','queued','cancelling'}]
s.setdefault('implementation_revisions',[]).append({'at':time.time(),'previous_manifest':s['manifest'],'reason':'Validate counterfactual parameter values during stage two and report all binding differences; revalidate stages one and two before rendering'})
s['manifest']={p.relative_to(root).as_posix():file_hash(p) for name in ('pipeline_new','prompts','templates','docs') for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts};s['status']='running';write_json(path,s)
feedback='Revalidate the preserved artifacts with the current fixed acceptance contract. Run check first. Repair the failures it reports and preserve correct material. Do not change the source or weaken the contract. Complete only this requested stage; downstream stages will be rerun separately.'
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=45,trust_env=False) as c:
 for stage in (1,2,3):
  s=read_json(path);assert not [n for n,v in s['manifest'].items() if file_hash(root/n)!=v]
  body={'stage':stage,'continuous':False,'profiles':s['profiles'],'budget':s['budget']}
  if stage<=2:body['review_feedback']=feedback
  r=c.post('/api/projects/'+s['project_id']+'/tasks',json=body);r.raise_for_status();current=r.json()['id'];s['tasks'].append({'stage':stage,'id':current,'contract_revalidation':stage<=2});write_json(path,s)
  print(json.dumps({'stage':stage,'task_id':current}),flush=True)
  while st.task(current)['status'] not in {'complete','failed','cancelled','interrupted'}:time.sleep(3)
  task=st.task(current);print(json.dumps({'stage':stage,'status':task['status'],'error':task.get('error')}),flush=True)
  if task['status']!='complete':s=read_json(path);s['status']=task['status'];write_json(path,s);raise SystemExit(1)
s=read_json(path);s['status']='complete';s['completed_at']=time.time();write_json(path,s);assert set(st.heads(s['project_id']))=={'1','2','3'};print('Latest reference contract stages 1-3 complete.',flush=True)
