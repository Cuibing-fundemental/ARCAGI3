import json
from pathlib import Path
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/run_1_to_5_state.json').read_text()); t=s.task(state['tasks'][-1]['task_id'])
with s.connect() as con:
 rows=con.execute("SELECT data FROM events WHERE task_id=? AND json_extract(data, '$.kind') IN ('api_request','api_response','api_request_failed','tool_error','budget_exhausted') ORDER BY id DESC LIMIT 3",(t['id'],)).fetchall()
for row in reversed(rows): print(json.dumps(json.loads(row[0])))
head=s.heads(state['project_id'])['2']; check=json.loads((Path(head['directory'])/'check_result.json').read_text())
print(json.dumps({'rule_cases':len(check['cases']),'logic_rules':len(check['tested_logic_rules']),'winning_path_observed':check['winning_path_observed'],'output_cap':t['budget']['max_output_tokens'],'stage5_status':t['status'],'stage5_error':t.get('error')}))
