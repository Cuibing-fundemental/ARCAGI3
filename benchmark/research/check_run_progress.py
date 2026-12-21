import json
from pathlib import Path
from pipeline_new.store import Store
state = json.loads(Path('.local/run_1_to_5_state.json').read_text())
store=Store()
task=store.task(state['tasks'][-1]['task_id'])
print(json.dumps({'task_id':task['id'],'stage':task['stage'],'status':task['status'],'attempts':task.get('attempts',[])}))
if task.get('attempts'):
    work=Path(task['attempts'][-1]['directory'])/'work'
    print(json.dumps({'files':[{'name':p.name,'bytes':p.stat().st_size} for p in work.iterdir() if p.is_file()]}))
    ctx=json.loads((work.parent/'context.json').read_text())
    print(json.dumps({'context_has_source': 'source_root' in ctx,'context_has_source_digest': 'source_digest' in ctx}))
