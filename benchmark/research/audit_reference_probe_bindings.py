"""Read-only independent audit of published counterfactual parameter bindings."""
from pathlib import Path
import copy
import json
from pipeline_new.common import read_json, load_module, canonical, write_json
from pipeline_new.store import Store
from pipeline_new.reference_contract import pointer, set_pointer, _decode, _state_updates

store = Store()
run = read_json(Path('.local/reference_contract_run_state.json'))
heads = store.heads(run['project_id'])
assert '2' in heads, 'Stage two must be published before audit'
first = Path(heads['1']['directory'])
second = Path(heads['2']['directory'])
plan = read_json(first / 'presentation_contract.json')
bindings = read_json(second / 'reference_bindings.json')
rows = {row['source_id']: row['map'] for row in read_json(second / 'reference_maps.json')['maps']}
module = load_module(second / 'game.py')
results = []
for probe in plan['probes']:
    errors = []
    try:
        level = copy.deepcopy(rows[probe['map_id']])
        change = bindings['probes'][probe['id']]
        for path, value in change.get('map_updates', {}).items():
            set_pointer(level, path, value)
        game = module.create_game()
        state = game.serialize_state(_state_updates(game.initial_game(level, 0), change.get('state_updates', {})))
        for key, expected in probe.get('source_data', {}).items():
            binding = bindings['maps'][probe['map_id']][key]
            observed = _decode(pointer(level, binding['map_path']), binding.get('map_values'))
            if canonical(observed) != canonical(expected):
                errors.append({'parameter': key, 'location': 'map', 'expected': expected, 'observed': observed})
            if plan['parameters'][key]['initial']:
                observed = _decode(pointer(state, binding['state_path']), binding.get('state_values'))
                if canonical(observed) != canonical(expected):
                    errors.append({'parameter': key, 'location': 'state', 'expected': expected, 'observed': observed})
    except Exception as exc:
        errors.append({'error': str(exc)})
    results.append({'id': probe['id'], 'status': 'failed' if errors else 'passed', 'errors': errors})
report = {'stage_two_task': heads['2']['task_id'], 'probes': results, 'status': 'failed' if any(r['errors'] for r in results) else 'passed'}
write_json(Path('.local/reference_contract_run/probe_binding_audit.json'), report)
print(json.dumps(report))
