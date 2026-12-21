"""Read a compact progress snapshot of the frozen fresh run."""
from pathlib import Path
import json,time
from pipeline_new.common import read_json
from pipeline_new.store import Store
p=Path('.local/reference_contract_run_state.json')
if not p.exists():print('No fresh run state yet.');raise SystemExit()
s=read_json(p);st=Store();out={'status':s['status'],'elapsed_minutes':round((time.time()-s['started_at'])/60,1),'manual_interventions':len(s['manual_interventions']),'heads':list(st.heads(s['project_id']))}
if s['tasks']:
 t=st.task(s['tasks'][-1]['id']);out.update(stage=t['stage'],task_status=t['status'],usage=t.get('usage'),error=t.get('error'),work=str(Path(t['attempts'][-1]['directory'])/'work') if t['attempts'] else None)
 with st.connect() as c:rows=c.execute('SELECT data FROM events WHERE task_id=? ORDER BY id DESC LIMIT 12',(t['id'],)).fetchall()
 es=[json.loads(r[0]) for r in reversed(rows)];out['last_events']=[{k:v for k,v in e.items() if k in {'kind','time','tool','error'}} for e in es][-5:]
print(json.dumps(out)[:7000])
if s['tasks']:
 with st.connect() as c:
  feedback=c.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data,'$.kind')='tool_result' AND json_extract(data,'$.tool')='run_python' ORDER BY id DESC LIMIT 1",(t['id'],)).fetchone()
 if feedback:
  e=json.loads(feedback[0]);body=e.get('content','');marker=body.rfind('Fixed stage check feedback:')
  print(json.dumps({'latest_script_time':e['time'],'feedback':body[marker:][-1600:] if marker>=0 else body[-600:]}))
