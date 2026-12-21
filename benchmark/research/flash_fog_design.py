"""Build and independently search three causally constrained fog layouts."""
import json
from pathlib import Path
from pipeline_new.common import load_module, write_json
from pipeline_new.search import prefix_bfs, rule_coverage
from pipeline_new.store import Store

run = json.loads(Path('.local/flash_1_to_5_state.json').read_text())
head = Store().heads(run['project_id'])['2']
game = load_module(Path(head['directory']) / 'game.py').create_game()
required = {'fog_of_war', 'shape_modifier_blocks', 'locked_colored_blocks',
            'collectible_items', 'conveyor_arrows', 'hole_obstacle', 'platform_block'}

def obj(tag, position, **properties):
    return {'tag': tag, 'position': list(position), **properties}

def goal(position, color=0):
    return {'position': list(position), 'shape': 1, 'color': color, 'rotation': 0}

maps = []
for variant in 'ABC':
    vertical = variant == 'B'
    bent = variant == 'C'
    point = lambda x: (0, x) if vertical else (x, 0)
    width, height = ((1, 28) if vertical else ((24, 6) if bent else (28, 1)))
    shift = int(bent)
    objects = [obj('ttfwljgohq', point(1)),
               obj('rjlbuycveu', point(3 + shift), required_shape=1),
               obj('hoswmpiqkw', point(4 + shift), goal_index=0),
               obj('vjotnebuqo', point(5 + shift), goal_index=0, becomes_invisible=True),
               obj('gbvqrjtaqo', point(6 + shift), direction='down' if vertical else 'right'),
               obj('npxgalaybz', point(17 + shift))]
    if bent:
        objects.append(obj('soyhouuebz', point(2)))
        objects.extend(obj('ihdgageizm', (x, y)) for x in range(width - 1) for y in range(1, height))
    end = (23, 5) if bent else point(27)
    level = {'id': 'stage-5-fog-of-war-' + variant, 'width': width, 'height': height,
             'start_x': 0, 'start_y': 0, 'start_shape': 0, 'start_color': 0, 'start_rotation': 0,
             'max_steps': 36, 'step_decrement': 2, 'fog': True,
             'goals': [goal(point(2 + shift), shift), goal(end, shift)], 'objects': objects}
    result = prefix_bfs(game, level, seed=42, max_expansions=10000, max_seconds=15)
    assert result['status'] == 'candidate', (variant, result['reason'])
    triggered = rule_coverage(game, level, result['actions'], 42)
    assert required <= set(triggered), (variant, required - set(triggered))
    print(json.dumps({'level_id': level['id'], 'solution_depth': len(result['actions']),
                      'actions': list(result['actions']), 'search_seconds': result['elapsed_seconds'],
                      'triggered_rules': triggered}))
    maps.append(level)
write_json(Path('.local/flash_fog_candidates.json'), maps)
