import json
from pathlib import Path
from pipeline_new.common import write_json
from pipeline_new.store import Store
s=Store(); path=Path('.local/flash_1_to_5_state.json'); state=json.loads(path.read_text()); heads=s.heads(state['project_id']); results=[]
for key,head in sorted(heads.items()):
 p=Path(head['directory']); check=json.loads((p/'check_result.json').read_text()); receipt=json.loads((p/'api_receipt.json').read_text()) if (p/'api_receipt.json').exists() else {}
 results.append({'stage':int(key),'status':head['status'],'origin':head['origin'],'directory':str(p),'model':receipt.get('model'),'case_count':len(check.get('cases',[])),'check':{k:v for k,v in check.items() if k not in {'cases','assumptions'} and not (k=='levels' and isinstance(v,list))}})
state['completed_stages']=[int(key) for key,h in heads.items() if h['status']=='complete']; state['status']='complete' if set(state['completed_stages'])==set(range(1,8)) else 'running';write_json(path,state)
write_json(Path('.local/flash_results.json'),{'project_id':state['project_id'],'stages':results})
print(json.dumps(results))
