"""Independent regression audit of the previously observed preview HUD defects.

Fixture-specific source attributes belong in this audit, never production code.
This script reads published artifacts and does not modify generated files.
"""
from pathlib import Path
import copy
import json,sys
from pipeline_new.common import read_json, write_json, load_module, file_hash
from pipeline_new.reference_contract import _new_source, _frame, _state_updates, json_value
from pipeline_new.store import Store

store=Store()
run=read_json(Path('.local/reference_contract_run_state.json'))
heads=store.heads(run['project_id'])
assert all(heads.get(str(stage),{}).get('status')=='complete' for stage in (1,2))
first,second=(Path(heads[str(stage)]['directory']) for stage in (1,2))
published=heads.get('3',{}).get('status')=='complete'
if published:third=Path(heads['3']['directory'])
else:
    assert '--unpublished' in sys.argv,'Stage three must be published unless an interim audit is explicitly requested'
    task=store.task(run['tasks'][-1]['id']);assert task['stage']==3
    third=Path(task['attempts'][-1]['directory'])/'work'
project=store.project(run['project_id'])
spec=read_json(first/'source_spec.json')
factory=getattr(load_module(Path(project['source_root'])/spec['module']),spec['factory'])
logic=load_module(second/'game.py')
adapter_hash=file_hash(third/'adapter.py')
renderer=load_module(third/'adapter.py')
level=read_json(second/'reference_maps.json')['maps'][0]['map']
bindings=read_json(second/'reference_bindings.json')['maps']['level_1']
counter_path=bindings['StepCounter']['state_path']
assert counter_path.count('/')==1,'Audit requires a top-level resource field'
counter_field=counter_path[1:]
initial=logic.create_game().initial_game(copy.deepcopy(level),0)
lives_field=next((field for field in ('lives','remaining_lives','undo') if hasattr(initial,field)),None)
assert lives_field is not None,'No declared remaining-attempts field found for this fixture'
rows=[]
for name,attributes,updates,region in (
    ('remaining_counter_21_of_42',{'/_step_counter_ui/current_steps':21},{counter_field:21},[13,61,55,63]),
    ('remaining_attempts_two',{'/aqygnziho':2},{lives_field:2},[56,61,64,63]),
):
    source=_new_source(factory,0,attributes=attributes)
    expected=_frame(source)
    adapter=renderer.create_adapter(logic.create_game(),[copy.deepcopy(level)],0)
    baseline=json_value(adapter.render_state(adapter.get_state(),copy.deepcopy(level)))
    state=_state_updates(adapter.get_state(),updates)
    actual=json_value(adapter.render_state(state,copy.deepcopy(level)))
    x0,y0,x1,y1=region
    differences=sum(expected[y][x]!=actual[y][x] for y in range(y0,y1) for x in range(x0,x1))
    rows.append({'id':name,'region':region,'status':'passed' if differences==0 else 'failed',
                 'state_updates':updates,'different_pixels':differences,
                 'changed_pixels':sum(baseline[y][x]!=actual[y][x] for y in range(y0,y1) for x in range(x0,x1)),
                 'original':expected,'adapter':actual})
assert file_hash(third/'adapter.py')==adapter_hash,'Renderer changed during audit; retry against a stable revision'
report={'status':'passed' if all(r['status']=='passed' for r in rows) else 'failed',
        'published_renderer':published,'adapter_hash':adapter_hash,'checks':rows}
write_json(Path('.local/reference_contract_run/dynamic_hud_audit.json'),report)
print(json.dumps({'status':report['status'],'checks':[{k:v for k,v in row.items() if k not in {'original','adapter'}} for row in rows]}))
