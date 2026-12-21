import json
from pathlib import Path
import httpx
from pipeline_new.store import Store
s=Store(); state=json.loads(Path('.local/flash_1_to_5_state.json').read_text())
head=s.heads(state['project_id'])['1']
value=json.loads((Path(head['directory'])/'additional_rules.json').read_text())
rule=next(r for r in value['rules'] if r['id']=='fog_of_war')
rule.update(scope='logic', exposure_entity_types=['fog_region'])
rule['description']='When Fog=True, locations outside a radius of 20 coordinate units from the player are hidden. This restricts observations available for decisions while leaving physical collision and goal rules unchanged.'
rule['state_changes']=['The visible region follows the player position; distant map objects are concealed from observation.', 'Physical objects and collisions persist outside the visible region.']
rule['boundary_cases']=['Fog is a logical information constraint even though it does not alter physics.', 'The visibility radius uses the same coordinate units as the map.', 'The step counter remains visible.']
with httpx.Client(base_url='http://127.0.0.1:8817',headers={'X-Workbench':'1'},timeout=150,trust_env=False) as c:
    r=c.post('/api/projects/'+state['project_id']+'/revision',json={'stage':1,'name':'additional_rules.json','content':json.dumps(value)})
    print(r.status_code, r.text[:1000]); r.raise_for_status()

