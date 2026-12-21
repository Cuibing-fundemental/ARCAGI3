"""Continue the bounded preview after model review; never schedule stages 4-7."""
from pathlib import Path
import json,time,httpx,sys,subprocess
from pipeline_new.common import read_json,write_json
from pipeline_new.store import Store
root=Path.cwd();store=Store(root/'.local');path=root/'.local/artwork_preview_state.json'
if len(sys.argv)==1:
    with (root/'.local/artwork_preview_driver.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-B',__file__,'drive'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print({'driver_pid':p.pid});sys.exit()
s=read_json(path);current=s['tasks'][-1]['id']
for next_stage in (2,3,None):
    while store.task(current)['status'] not in {'complete','failed','cancelled','interrupted'}:time.sleep(3)
    t=store.task(current)
    if t['status']!='complete':
        s=read_json(path);s['status']=t['status'];write_json(path,s);sys.exit(1)
    if next_stage==2:
        result=subprocess.run([sys.executable,'.local/audit_artwork_assets.py'],check=True,capture_output=True,text=True)
        print(result.stdout,flush=True)
        rows=read_json(root/'.local/artwork_preview/asset_audit.json')
        if any(not r.get('matches') for r in rows):
            s=read_json(path);s['status']='asset_audit_failed';write_json(path,s);sys.exit(2)
    if next_stage is None:break
    s=read_json(path)
    with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=40,trust_env=False) as c:
        r=c.post('/api/projects/'+s['project_id']+'/tasks',json={'stage':next_stage,'continuous':False,'profiles':s['profiles'],'budget':s['budget']});r.raise_for_status();new=r.json()
    current=new['id'];s['tasks'].append({'stage':next_stage,'id':current});s['status']='running';write_json(path,s)
    print({'stage':next_stage,'task_id':current},flush=True)
s=read_json(path);s['status']='complete';s['completed_at']=time.time();write_json(path,s)
assert set(store.heads(s['project_id']))=={'1','2','3'}
print('Stages 1-3 complete.',flush=True)
