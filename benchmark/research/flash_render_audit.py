import copy,json
from dataclasses import replace
from pathlib import Path
from pipeline_new.common import load_module,write_json
from pipeline_new.store import Store
s=Store(); run=json.loads(Path('.local/flash_1_to_5_state.json').read_text()); heads=s.heads(run['project_id'])
g=load_module(Path(heads['2']['directory'])/'game.py').create_game()
task=s.task(next(r['task_id'] for r in reversed(run['tasks']) if r['stage']==3)); work=Path(task['attempts'][-1]['directory'])/'work'; mod=load_module(work/'adapter.py')
base={'id':'render-audit','width':8,'height':5,'start_x':0,'start_y':2,'start_shape':4,'start_color':0,'start_rotation':0,'max_steps':20,'step_decrement':1,'fog':False,'goals':[{'position':[7,2],'shape':4,'color':0,'rotation':0}],'objects':[{'tag':'npxgalaybz','position':[2,2]},{'tag':'gbvqrjtaqo','position':[3,3],'direction':'right'},{'tag':'rjlbuycveu','position':[4,3],'required_shape':1}]}
a=mod.create_adapter(g,[base],0); state=a.get_state()
def pixels(level=base,**changes):
    current=g.initial_game(level,0)
    if changes:current=replace(current,**changes)
    return a.render_state(current,level)
initial=pixels(); results=[]
def changed(name,frame):
    count=sum(x!=y for r1,r2 in zip(initial,frame) for x,y in zip(r1,r2)); results.append({'case':name,'changed_pixels':count,'status':'passed' if count else 'failed'})
changed('player_color',pixels(color_idx=1))
changed('symmetric_shape_rotation',pixels(rotation_idx=1))
changed('remaining_steps',pixels(step_counter=19))
changed('remaining_lives',pixels(lives=2))
changed('consumed_item',pixels(collected=('c_2_2',)))
level=copy.deepcopy(base);level['goals'][0]['color']=1;changed('goal_color',pixels(level))
level=copy.deepcopy(base);level['objects'][1]['direction']='left';changed('conveyor_direction',pixels(level))
level=copy.deepcopy(base);level['objects'][2]['required_shape']=2;changed('locked_shape_requirement',pixels(level))
level=copy.deepcopy(base);level['width']=40;level['goals'][0]['position']=[35,2];level['objects']=[{'tag':'ihdgageizm','position':[30,2]}];clear=pixels(level);level['fog']=True;fog=pixels(level);assert clear!=fog,'fog hides distant objects';results.append({'case':'fog_visibility','status':'passed'})
write_json(Path('.local/flash_independent_render_checks.json'),results)
write_json(Path('.local/flash_render_preview.json'),initial)
print(json.dumps(results))

