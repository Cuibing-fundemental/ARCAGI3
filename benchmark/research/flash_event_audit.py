import copy
import json
import random
from dataclasses import replace
from pathlib import Path

from pipeline_new.common import load_module, write_json
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
heads = Store().heads(run['project_id'])
game = load_module(Path(heads['2']['directory']) / 'game.py').create_game()
base = {'id': 'event-audit', 'width': 10, 'height': 3, 'start_x': 0, 'start_y': 0,
        'start_shape': 0, 'start_color': 0, 'start_rotation': 0, 'max_steps': 30,
        'step_decrement': 1, 'fog': False,
        'goals': [{'position': [1, 0], 'shape': 0, 'color': 0, 'rotation': 0},
                  {'position': [9, 0], 'shape': 0, 'color': 0, 'rotation': 0}],
        'objects': [{'tag': 'hoswmpiqkw', 'position': [2, 0], 'goal_index': 0},
                    {'tag': 'vjotnebuqo', 'position': [3, 0], 'goal_index': 0, 'becomes_invisible': True},
                    {'tag': 'rjlbuycveu', 'position': [4, 0], 'required_shape': 0}]}
state = game.initial_game(base, 0)
results = []
for x, rule in ((1, 'goal_matching'), (2, 'hole_obstacle'), (3, 'platform_block'), (4, 'locked_colored_blocks')):
    child = game.transition(state, 4)
    events = game.triggered_rules(state, 4, child)
    assert child.x == x and rule in events, (x, rule, events)
    results.append({'case': 'actual_passage_' + rule, 'status': 'passed'})
    state = child
level = copy.deepcopy(base)
level['objects'] = [{'tag': 'gbvqrjtaqo', 'position': [8, 2], 'direction': 'right'}]
state = replace(game.initial_game(level, 0), x=5, step_counter=1)
child = game.transition(state, 4)
assert child.x == 0 and child.lives == 2
assert 'conveyor_arrows' not in game.triggered_rules(state, 4, child)
results.append({'case': 'reset_with_unrelated_conveyor', 'status': 'passed'})
for name, wall, steps in (('perpendicular_conveyor', None, 30),
                          ('single_cell_perpendicular_conveyor', [1, 2], 30),
                          ('conveyor_then_life_reset', None, 1)):
    level = copy.deepcopy(base)
    level['height'] = 7
    level['objects'] = [{'tag': 'gbvqrjtaqo', 'position': [1, 0], 'direction': 'down'}]
    if wall:
        level['objects'].append({'tag': 'ihdgageizm', 'position': wall})
    state = replace(game.initial_game(level, 0), step_counter=steps)
    child = game.transition(state, 4)
    assert 'conveyor_arrows' in game.triggered_rules(state, 4, child), name
    results.append({'case': name, 'status': 'passed'})
level['objects'] = [{'tag': 'soyhouuebz', 'position': [1, 0]}]
assert 'shape_modifier_blocks' in game.exposed_rules(level)
results.append({'case': 'color_only_modifier_exposure', 'status': 'passed'})

old_root = Path('.local/tasks/90d738977bb84157ba3aaa58c292b7cb/stage2-ebe9627e60b047a788fb585325afc9d9/work')
old = load_module(old_root / 'game.py').create_game()
package = json.loads((Path(heads['5']['directory']) / 'campaigns.json').read_text())
rng = random.Random(17)
steps = 0
for entry in package['levels']:
    level = entry['map']
    before, after = old.initial_game(level, 0), game.initial_game(level, 0)
    for _ in range(120):
        if old.is_terminal(before):
            before, after = old.initial_game(level, 0), game.initial_game(level, 0)
        action = rng.choice((1, 2, 3, 4, 5, 6))
        before, after = old.transition(before, action), game.transition(after, action)
        assert old.serialize_state(before) == game.serialize_state(after), entry['map']['id']
        steps += 1
results.append({'case': 'physics_preserved', 'status': 'passed', 'transitions': steps})
write_json(Path('.local/flash_event_audit.json'), results)
print(json.dumps(results))
