import json
from pathlib import Path

from pipeline_new.actions import read_actions
from pipeline_new.common import load_module, write_json
from pipeline_new.store import Store

store = Store()
run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
heads = store.heads(run['project_id'])
assert all(heads[str(stage)]['status'] == 'complete' for stage in range(1, 8))
roots = {key: Path(head['directory']) for key, head in heads.items()}
search = json.loads((roots['6'] / 'search_results.json').read_text())
replay = json.loads((roots['7'] / 'replay_results.json').read_text())
package = json.loads((roots['5'] / 'campaigns.json').read_text())
game = load_module(roots['2'] / 'game.py').create_game()
adapter = load_module(roots['3'] / 'adapter.py')
rows = []
fog_checks = []
for entry in package['levels']:
    level = entry['map']
    result = next(row for row in search['results'] if row['level_id'] == level['id'])
    assert result['status'] == 'candidate'
    path = read_actions(roots['6'] / result['actions_file'], result['action_count'])
    assert len(path) == result['solution_depth']
    assert set(entry['required_rules']) <= set(result['triggered_rules'])
    state = game.initial_game(level, package['seed'])
    for action in path:
        child = game.transition(state, action)
        events = set(game.triggered_rules(state, action, child))
        dx, dy = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0), 5: (0, 0), 6: (0, 0)}[action]
        target = [state.x + dx, state.y + dy]
        tags = {obj['tag'] for obj in level['objects'] if obj['position'] == target}
        for rule, required_tags in (
            ('locked_colored_blocks', {'rjlbuycveu'}),
            ('hole_obstacle', {'ghizzeqtoh', 'hoswmpiqkw'}),
            ('platform_block', {'vjotnebuqo'}),
            ('conveyor_arrows', {'gbvqrjtaqo'}),
        ):
            if rule in events:
                assert tags & required_tags, (level['id'], rule, target)
        state = child
    assert game.is_goal(state), level['id']
    if level['fog']:
        clear_level = {**level, 'fog': False}
        renderer = adapter.create_adapter(game, [level], package['seed'])
        hidden = renderer.render_state(game.initial_game(level, package['seed']), level)
        clear = renderer.render_state(game.initial_game(clear_level, package['seed']), clear_level)
        assert json.dumps(hidden) != json.dumps(clear), 'Fog must conceal actual initial geometry'
        fog_checks.append({'level_id': level['id'], 'status': 'passed'})
    rows.append({'level_id': level['id'], 'stage_id': entry['stage_id'], 'variant': entry['variant'],
                 'solution_depth': len(path), 'actions_file': str(roots['6'] / result['actions_file']),
                 'action_count': len(path), 'required_rules': entry['required_rules'],
                 'triggered_rules': result['triggered_rules'], 'expanded_nodes': result['expanded_nodes'],
                 'search_seconds': result['elapsed_seconds'], 'replay_status': next(row['status'] for row in replay['levels'] if row['level_id'] == level['id'])})
assert len(rows) == 15 and len(fog_checks) == 3
summary = {'project_id': run['project_id'], 'status': 'passed', 'levels': rows,
           'campaigns': replay['campaigns'], 'fog_visibility': fog_checks,
           'total_search_seconds': sum(row['search_seconds'] for row in rows),
           'directories': {key: str(value) for key, value in roots.items()}}
write_json(Path('.local/flash_6_7_results.json'), summary)
run.update(completed_stages=list(range(1, 8)), status='complete')
write_json(Path('.local/flash_1_to_5_state.json'), run)
for row in rows:
    print(json.dumps(row))
print(json.dumps({key: summary[key] for key in ('status', 'campaigns', 'fog_visibility', 'total_search_seconds')}))
