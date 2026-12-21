import json
from pathlib import Path
from types import SimpleNamespace

from pipeline_new.common import write_json
from pipeline_new.runtime import check_adapter, load_game
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
heads = Store().heads(run['project_id'])
assert all(heads[str(stage)]['status'] == 'complete' for stage in range(1, 6))
inputs = {key: head['directory'] for key, head in heads.items()}
package = json.loads((Path(inputs['5']) / 'campaigns.json').read_text())
ctx = {'stage': 5, 'work': inputs['5'], 'inputs': inputs}
domain = load_game(ctx)
result = check_adapter(ctx, domain, SimpleNamespace(maps=[entry['map'] for entry in package['levels']]))
result['scope'] = 'generated_campaign_adapter_smoke'
result['full_solution_replay_checked'] = False
write_json(Path('.local/flash_campaign_adapter_checks.json'), result)
print(json.dumps(result))
