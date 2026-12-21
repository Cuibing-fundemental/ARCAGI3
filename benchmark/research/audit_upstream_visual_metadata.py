"""Independently audit original-map visual metadata without modifying run artifacts."""
from pathlib import Path
import json
from pipeline_new.store import Store
from pipeline_new.common import load_module,write_json
root=Path.cwd();st=Store(root/'.local');s=json.loads((root/'.local/artwork_preview_state.json').read_text());h=st.heads(s['project_id']);d=Path(h['1']['directory']);maps=json.loads((d/'maps.json').read_text());source=load_module(root/'examples/ls20/source/ls20.py');rows=[]
for index,m in enumerate(maps['maps']):
 original=source.levels[index]
 targets=[e for e in m['entities'] if e['type']=='target']
 expected={k:original.get_data(k) for k in ('kvynsvxbpi','GoalColor','GoalRotation','StepCounter','StepsDecrement','Fog','StartShape','StartColor','StartRotation')}
 rows.append({'source_id':m['id'],'original_parameters':expected,'extracted_target_properties':[e['properties'] for e in targets],'extracted_data':m.get('data',{}),'original_sprite_count':len(original.get_sprites()),'extracted_entity_count':len(m['entities']),'target_requirements_explicit':all(all(k in e['properties'] for k in ('required_shape','required_color','required_rotation')) for e in targets)})
write_json(root/'.local/artwork_preview/upstream_visual_audit.json',{'maps':rows,'entity_types':maps['entity_types']})
print(json.dumps(rows))

