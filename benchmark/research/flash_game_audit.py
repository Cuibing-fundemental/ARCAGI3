import json
from pathlib import Path
from pipeline_new.store import Store
from pipeline_new.common import load_module
s=Store(); run=json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task=s.task(next(row['task_id'] for row in reversed(run['tasks']) if row['stage']==2))
work=Path(task['attempts'][-1]['directory'])/'work'
g=load_module(work/'game.py').create_game()
def level(name,objects=None,max_steps=20):
 return {'id':name,'width':5,'height':3,'start_x':0,'start_y':1,'start_shape':0,'start_color':0,'start_rotation':0,'max_steps':max_steps,'step_decrement':1,'fog':False,'goals':[{'position':[4,0],'shape':0,'color':0,'rotation':0}],'objects':objects or []}
results=[]
m=level('review-wall-with-distant-mechanisms',[{'tag':'ihdgageizm','position':[1,1]},{'tag':'rjlbuycveu','position':[2,0],'required_shape':1},{'tag':'ghizzeqtoh','position':[3,0]},{'tag':'vjotnebuqo','position':[4,2]}])
a=g.initial_game(m,0); b=g.transition(a,4); events=set(g.triggered_rules(a,4,b))
assert 'collision' in events and not events & {'locked_colored_blocks','hole_obstacle','platform_block','conveyor_arrows'}, events
results.append({'case':'wall_with_distant_mechanisms','status':'passed','events':sorted(events)})
m=level('review-life-reset-without-conveyor',max_steps=4); a=g.initial_game(m,0)
for action in [4,4,4,4]:
 b=g.transition(a,action); events=set(g.triggered_rules(a,action,b)); assert 'conveyor_arrows' not in events, events; a=b
assert a.lives==2 and (a.x,a.y)==(0,1),(a.lives,a.x,a.y)
results.append({'case':'life_reset_without_conveyor','status':'passed','lives':a.lives})
print(json.dumps(results))
Path('.local/flash_independent_game_checks.json').write_text(json.dumps(results,indent=2))
