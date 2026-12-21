from pathlib import Path
p=Path('.local/export_reference_contract_results.py');s=p.read_text();start=s.index('events={};summaries=[]');end=s.index("write_json(out/'comparison_data.json'",start)
new='''events={};summaries=[];history=[]
for record in state['tasks']:
 task=store.task(record['id'])
 with store.connect() as c:data=[json.loads(r[0]) for r in c.execute('SELECT data FROM events WHERE task_id=? ORDER BY id',(task['id'],)).fetchall()]
 events[task['id']]={'stage':task['stage'],'tool_errors':sum(e['kind']=='tool_error' for e in data),'check_failures':sum(e['kind']=='check_failed' for e in data),'automatic_context_recoveries':sum(e['kind']=='dsh_context_recovered' for e in data)}
 history.append({'stage':task['stage'],'task_id':task['id'],'status':task['status'],'attempts':len(task['attempts']),'usage':task.get('usage'),'review_feedback':task.get('review_feedback','')})
for stage in ('1','2','3'):
 task=store.task(heads[stage]['task_id']);summaries.append({'stage':int(stage),'task_id':task['id'],'status':task['status'],'attempts':len(task['attempts']),'usage':task.get('usage'),'check':read_json(Path(heads[stage]['directory'])/'check_result.json')})
preparatory=read_json(root/'.local'/state['preparatory_attempt']) if state.get('preparatory_attempt') else None
'''
s=s[:start]+new+s[end:];s=s.replace("'implementation_unchanged':True", "'implementation_unchanged_since_revalidation':True,'implementation_revision_count':len(state.get('implementation_revisions',[])),'preparatory_attempt_interventions':preparatory.get('manual_interventions',[]) if preparatory else [],'run_history':history")
p.write_text(s)
