"""Probe the paused LS20 artifact using an isolated copy and a rule-derived action assertion."""
from pathlib import Path
import copy, shutil
from pipeline_new.common import read_json, write_json
from pipeline_new.store import Store
from pipeline_new.runtime import validate
from pipeline_new.actions import write_actions
root=Path.cwd(); store=Store(root/'.local'); state=read_json(root/'.local/artwork_preview_state.json')
task=store.task(state['tasks'][-1]['id']); assert task['status']=='cancelled' and task['stage']==2
attempt=Path(task['attempts'][-1]['directory']);ctx=read_json(attempt/'context.json')
probe=root/'.local/rule_verification_ls20_probe';assert not probe.exists();shutil.copytree(attempt/'work',probe)
ctx.update(work=str(probe));ctx['inputs']={**ctx['inputs'],'2':str(probe)}
core=read_json(Path(ctx['inputs']['1'])/'core_rules.json');extra=read_json(Path(ctx['inputs']['1'])/'additional_rules.json')
rule=next(r for r in core['rules']+extra['rules'] if r['id']=='actions')
print('EXTRACTED_ACTION_RULE',rule['description'],rule['condition'])
package=read_json(probe/'rule_cases.json');package['schema_version']='pipeline-new/rule-cases/v2'
package['verification']={r['id']:{'mode':'transition','rationale':'Existing transition cases retained for this rejection probe.'} for r in core['rules']+extra['rules'] if r.get('scope','logic')=='logic' and r['status']=='supported' and r['reachable']}
package['verification']['actions']={'mode':'invariant','rationale':'The extracted LS20 action vocabulary contains only the four directional actions.','check_actions':True}
case=copy.deepcopy(package['cases'][0]);case.update(id='original-action-vocabulary',description='Only the four directional actions are available.',kind='invariant',rule_ids=['actions'],actions_file='rule_paths/action-vocabulary-probe.bin',action_count=0)
case['expectations']=case['expectations'][:1];case['expectations'][0]['available_actions']=[1,2,3,4]
write_actions(probe/case['actions_file'],[]);package['cases'].insert(0,case);write_json(probe/'rule_cases.json',package)
try:
    validate(ctx)
except ValueError as exc:
    assert 'Available action mismatch: original-action-vocabulary' in str(exc),str(exc)
    result={'status':'expected_rejection','error':str(exc),'published_artifacts_changed':False}
else:
    raise AssertionError('The extra actions should have been rejected')
write_json(root/'.local/rule_verification_ls20_probe_result.json',result);print(result)
