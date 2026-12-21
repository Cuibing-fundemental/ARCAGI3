import json
from collections import Counter
from pathlib import Path
from pipeline_new.common import write_json
from pipeline_new.manager import make_context
from pipeline_new.runtime import search_all, validate
from pipeline_new.store import Store, new_id

store = Store()
run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
task = store.task(run['tasks'][-1]['task_id'])
source = Path(task['attempts'][-1]['directory']) / 'work' / 'campaigns.json'
package = json.loads(source.read_text())
fog = {level['id']: level for level in json.loads(Path('.local/flash_fog_candidates.json').read_text())}
for entry in package['levels']:
    if entry['map']['id'] in fog:
        entry['map'] = fog[entry['map']['id']]
work = Path('.local/repair_reviews') / new_id() / 'work'
work = work.resolve()
write_json(work / 'campaigns.json', package)
budget = {**run['budget'], 'search_seconds': 5, 'max_expansions': 10000}
ctx = make_context(store, store.project(run['project_id']), 5, work, budget, source_access=False)
write_json(work.parent / 'context.json', ctx)
write_json(Path('.local/flash_candidate_review_state.json'), {'work': str(work), 'source': str(source)})
print(json.dumps({'static_check': validate(ctx), 'work': str(work)}), flush=True)
try:
    print(json.dumps(search_all(ctx)), flush=True)
except ValueError as error:
    print(str(error), flush=True)
results = json.loads((work / 'search_results.json').read_text())['results']
print(json.dumps({'counts': dict(Counter(row['status'] for row in results)),
                  'failed': [{'level_id': row['level_id'], 'reason': row['reason'], 'missing': row.get('missing_rules', [])}
                             for row in results if row['status'] != 'candidate']}))
