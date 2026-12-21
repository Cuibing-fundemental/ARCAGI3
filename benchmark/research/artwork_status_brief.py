from pathlib import Path
from pipeline_new.common import read_json
from pipeline_new.store import Store
import json,time
s=read_json(Path('.local/artwork_preview_state.json'));store=Store(Path('.local'));t=store.task(s['tasks'][-1]['id']); events=[]; cursor=0
while rows:=store.events(t['id'],cursor):events.extend(rows);cursor=rows[-1]['id']
errors=[e for e in events if e['kind']=='tool_error']
print(json.dumps({'status':s['status'],'elapsed_minutes':round((time.time()-s['started_at'])/60,1),'stage':t['stage'],'task_status':t['status'],'requests':t.get('usage',{}).get(str(t['stage']),{}).get('requests'),'error':t.get('error'),'last_error':errors[-1].get('error','')[-250:] if errors else None,'last_event':{k:v for k,v in events[-1].items() if k in {'time','kind','name','status'}} if events else None,'work':str(Path(t['attempts'][-1]['directory'])/'work') if t.get('attempts') else None}))
