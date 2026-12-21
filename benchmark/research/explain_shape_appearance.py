import json
from pathlib import Path
from pipeline_new.store import Store
store=Store()
state=json.loads(Path('.local/run_1_to_5_state.json').read_text())
head=store.heads(state['project_id'])['1']
for name in ('core_rules.json','additional_rules.json'):
    data=json.loads((Path(head['directory'])/name).read_text())
    for rule in data['rules']:
        if any(term in rule['id'] for term in ('shape','pad','rotat','color')):
            print('RULE',json.dumps(rule))
task=store.task(state['tasks'][-1]['task_id'])
work=Path(task['attempts'][-1]['directory'])/'work'
print('WORK',str(work))
for name in ('game.py','map_protocol.json','example_maps.json','rule_cases.json'):
    path=work/name
    if path.suffix=='.py':
        lines=path.read_text().splitlines()
        for index,line in enumerate(lines,1):
            if any(term in line.lower() for term in ('shape','appearance','pad','rotat','color','triggered_rules','def get_status')):
                print(f'GAME:{index}: {line}')
    elif name=='rule_cases.json':
        data=json.loads(path.read_text())
        print('ASSUMPTIONS',json.dumps(data.get('assumptions',[])))
        cases=[c for c in data['cases'] if 'appearance' in c['id'] or 'shape-appearance-mapping' in c['rule_ids']]
        for case in cases:
            print('APPEARANCE_CASE',json.dumps({k:v for k,v in case.items() if k!='expectations'}))
            print('APPEARANCE_EXPECTATIONS',json.dumps(case['expectations'])[:2500])
    elif name=='map_protocol.json':
        data=json.loads(path.read_text())
        print('APPEARANCE_BINDING',json.dumps(data['rule_bindings'].get('shape-appearance-mapping')))
