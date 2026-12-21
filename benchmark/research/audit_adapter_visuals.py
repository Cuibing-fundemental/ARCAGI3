"""Check independent frame contrasts at the original decision-relevant regions."""
from pathlib import Path
from dataclasses import replace
import copy,json
from pipeline_new.common import load_module,read_json,write_json
from pipeline_new.store import Store
root=Path.cwd();out=root/'.local/artwork_preview';st=Store(root/'.local');run=read_json(root/'.local/artwork_preview_state.json');heads=st.heads(run['project_id']);assert set(heads)=={'1','2','3'}
game=load_module(Path(heads['2']['directory'])/'game.py').create_game();module=load_module(Path(heads['3']['directory'])/'adapter.py');refs=read_json(Path(heads['2']['directory'])/'reference_maps.json')['maps'];source_maps=read_json(Path(heads['1']['directory'])/'maps.json')['maps'];rows=[];frames=[]
def pixels(level,**changes):
 adapter=module.create_adapter(game,[copy.deepcopy(level)],0);state=adapter.get_state()
 if changes:state=replace(state,**changes)
 value=adapter.render_state(state,copy.deepcopy(level))
 return value.tolist() if hasattr(value,'tolist') else value

def check(name,a,b,region=(0,0,64,64)):
 x0,y0,x1,y1=region;count=sum(a[y][x]!=b[y][x] for y in range(max(0,y0),min(64,y1)) for x in range(max(0,x0),min(64,x1)))
 rows.append({'case':name,'status':'passed' if count else 'failed','changed_pixels_in_region':count,'changed_pixels_total':sum(a[y][x]!=b[y][x] for y in range(64) for x in range(64)),'region':list(region)})
 return count
base=copy.deepcopy(refs[0]['map']);base['fog_enabled']=False;a=pixels(base)
check('hud_player_shape',a,pixels(base,shape_index=1),(0,53,12,64))
check('hud_player_color',a,pixels(base,color_index=1),(0,53,12,64))
check('hud_asymmetric_player_rotation',pixels(base,shape_index=3,rotation_index=0),pixels(base,shape_index=3,rotation_index=1),(0,53,12,64))
check('hud_remaining_steps',a,pixels(base,step_counter=21),(12,60,59,64))
check('hud_remaining_lives',a,pixels(base,lives=2),(58,60,64,64))
original_target=next(e for e in source_maps[0]['entities'] if e['type']=='target');tx,ty=original_target['position'];region=(tx-1,ty-1,tx+6,ty+6)
check('target_completion',a,pixels(base,matched_targets=((base['targets'][0]['x'],base['targets'][0]['y']),)),region)
for field,new_value in [('required_shape',1),('required_color',1)]:
 level=copy.deepcopy(base);level['targets'][0][field]=new_value;check('target_'+field,a,pixels(level),region)
level=copy.deepcopy(base);level['targets'][0]['required_shape']=3;other=copy.deepcopy(level);other['targets'][0]['required_rotation']=1
check('target_asymmetric_rotation',pixels(level),pixels(other),region)
for ref in refs:
 level=copy.deepcopy(ref['map'])
 if level.get('time_bonuses'):
  bonus=level['time_bonuses'][0];pos=(bonus['x'],bonus['y']);first=pixels(level);second=pixels(level,collected_bonuses=(pos,));check('consumed_time_bonus',first,second);break
else:rows.append({'case':'consumed_time_bonus','status':'not_tested','reason':'No time bonus was retained in converted reference maps'})
fog=copy.deepcopy(refs[-1]['map']);fog['fog_enabled']=True;first=pixels(fog);fog['fog_enabled']=False;second=pixels(fog);check('fog_visibility',first,second)
write_json(out/'independent_visual_checks.json',{'project_id':run['project_id'],'cases':rows,'scope':'Region-specific contrastive rendering checks; this does not prove all visual semantics or original-source equivalence.'})
print(json.dumps(rows))

