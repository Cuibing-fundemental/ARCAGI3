"""Compare converted reference attributes with original-level initial parameters."""
from pathlib import Path
import json
from pipeline_new.store import Store
from pipeline_new.common import read_json,write_json,load_module
root=Path.cwd();store=Store(root/'.local');run=read_json(root/'.local/artwork_preview_state.json');heads=store.heads(run['project_id']);module=load_module(Path(heads['2']['directory'])/'game.py');game=module.create_game();refs=read_json(Path(heads['2']['directory'])/'reference_maps.json')['maps'];original=load_module(root/'examples/ls20/source/ls20.py');rows=[]
for index,row in enumerate(refs):
 level=row['map'];state=game.initial_game(level,0);source=original.levels[index]
 expected={'shape':source.get_data('StartShape'),'palette_color':source.get_data('StartColor'),'rotation_degrees':source.get_data('StartRotation')}
 actual={'shape':state.shape_index,'palette_color':module.COLOR_CYCLE[state.color_index],'rotation_degrees':state.rotation_index*90}
 goals=[]
 values=[source.get_data(k) for k in ('kvynsvxbpi','GoalColor','GoalRotation')];values=[v if isinstance(v,list) else [v] for v in values]
 for goal_index,target in enumerate(level['targets']):
  e={'shape':values[0][goal_index],'palette_color':values[1][goal_index],'rotation_degrees':values[2][goal_index]};a={'shape':target['required_shape'],'palette_color':module.COLOR_CYCLE[target['required_color']],'rotation_degrees':90*target['required_rotation']};goals.append({'expected':e,'actual':a,'matches':e==a})
 rows.append({'source_id':row['source_id'],'fog':{'expected':bool(source.get_data('Fog')),'actual':bool(level.get('fog_enabled',False))},'player':{'expected':expected,'actual':actual,'matches':expected==actual},'targets':goals})
write_json(root/'.local/artwork_preview/reference_attribute_audit.json',{'maps':rows,'scope':'Preservation of original-map initial attributes only; no original behavioral equivalence check.'});print(json.dumps(rows))

