"""Export completed bounded-run evidence without changing generated artifacts."""
from pathlib import Path
import json,re
from pipeline_new.common import read_json,write_json,file_hash
from pipeline_new.store import Store
root=Path.cwd();state=read_json(root/'.local/reference_contract_run_state.json');store=Store();heads=store.heads(state['project_id']);assert state['status']=='complete' and set(heads)=={'1','2','3'}
assert not [name for name,value in state['manifest'].items() if file_hash(root/name)!=value]
out=root/'.local/reference_contract_run';out.mkdir(exist_ok=True)
expected=read_json(Path(heads['1']['directory'])/'source_frames.json');snapshot=read_json(Path(heads['1']['directory'])/'source_snapshot.json');actual=read_json(Path(heads['3']['directory'])/'reference_frames.json');plan=read_json(Path(heads['1']['directory'])/'presentation_contract.json');bindings=read_json(Path(heads['2']['directory'])/'reference_bindings.json')
by_id={row['source_id']:row for row in actual['frames']};originals={row['id']:row['pixels'] for row in expected['maps']};rows=[]
for item in snapshot['maps']:
 name=item['id'];a=originals[name];b=by_id[name]['pixels'];changed=sum(x!=y for ar,br in zip(a,b) for x,y in zip(ar,br));rows.append({'source_id':name,'pixels_different':changed,'parameter_count':len(item['parameters']),'original':a,'adapter':b})
events={};summaries=[];history=[]
for record in state['tasks']:
 task=store.task(record['id'])
 with store.connect() as c:data=[json.loads(r[0]) for r in c.execute('SELECT data FROM events WHERE task_id=? ORDER BY id',(task['id'],)).fetchall()]
 script_failures=[]
 for event in data:
  match=re.search(r'Fixed stage check feedback: (.*)',event.get('content','')) if event['kind']=='tool_result' else None
  if match:
   try:
    feedback=json.loads(match.group(1))
    if feedback.get('status')=='failed':script_failures.append(feedback.get('error','unknown'))
   except ValueError:pass
 events[task['id']]={'stage':task['stage'],'tool_errors':sum(e['kind']=='tool_error' for e in data),'explicit_check_tool_errors':sum(e['kind']=='tool_error' and e.get('tool')=='check' for e in data),'script_acceptance_failures':len(script_failures),'distinct_script_acceptance_messages':len(set(script_failures)),'automatic_context_recoveries':sum(e['kind']=='dsh_context_recovered' for e in data)}
 history.append({'stage':task['stage'],'task_id':task['id'],'status':task['status'],'attempts':len(task['attempts']),'usage':task.get('usage'),'review_feedback':task.get('review_feedback','')})
for stage in ('1','2','3'):
 task=store.task(heads[stage]['task_id']);summaries.append({'stage':int(stage),'task_id':task['id'],'status':task['status'],'attempts':len(task['attempts']),'usage':task.get('usage'),'check':read_json(Path(heads[stage]['directory'])/'check_result.json')})
preparatory=read_json(root/'.local'/state['preparatory_attempt']) if state.get('preparatory_attempt') else None
write_json(out/'comparison_data.json',{'maps':rows})
write_json(out/'run_summary.json',{'project_id':state['project_id'],'model':state['model'],'elapsed_seconds':state['completed_at']-state['started_at'],'manual_interventions':state['manual_interventions'],'implementation_unchanged_since_latest_revision':True,'implementation_unchanged_since_revalidation':not bool(state.get('stage_three_resumes')),'stage_three_resumes':state.get('stage_three_resumes',[]),'implementation_revision_count':len(state.get('implementation_revisions',[])),'preparatory_attempt_interventions':preparatory.get('manual_interventions',[]) if preparatory else [],'run_history':history,'parameters_checked':sum(r['parameter_count'] for r in rows),'visual_probes':len(plan['probes']),'map_differences':[{k:v for k,v in r.items() if k not in {'original','adapter'}} for r in rows],'events':events,'stages':summaries})
print(json.dumps({'maps':len(rows),'differing_pixels':sum(r['pixels_different'] for r in rows),'parameters':sum(r['parameter_count'] for r in rows),'probes':len(plan['probes']),'manual_interventions':len(state['manual_interventions'])}))
