"""Generic model-based breadth-first search with pluggable game adapters.

An adapter exports create_model(level). The returned model provides a hashable
initial_state, actions(state), transition(state, action) returning
(next_state, outcome), and replay(actions) returning a boolean. Outcomes are
'continue', 'win', or 'lose'. A successful result is reported only after replay.
"""
from __future__ import annotations

import argparse
from collections import deque
from enum import Enum
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def allowed_action(action):
    """Exclude ARC actions 6 and 7 while preserving adapter action objects."""
    action_id = action.value if isinstance(action, Enum) else action
    return action_id not in (6, 7)


def load_adapter(path: Path):
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f'Adapter file not found: {path}')
    spec = importlib.util.spec_from_file_location('model_bfs_adapter', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load adapter: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def save_result(path: Path, level: int, result: dict) -> None:
    """Replace one level's result, preserving results for other levels."""
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict) or not isinstance(data.get('levels'), dict):
            raise ValueError(f'Invalid results file: {path}; expected a levels object')
    else:
        data = {'levels': {}}
    data['levels'][str(level)] = result
    output = json.dumps(data, indent=2, ensure_ascii=False)
    for entry in data['levels'].values():
        if isinstance(entry, dict) and isinstance(entry.get('actions'), list):
            actions = entry['actions']
            multiline = json.dumps(actions, indent=2, ensure_ascii=False).replace('\n', '\n      ')
            output = output.replace(multiline, json.dumps(actions, ensure_ascii=False))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.bfs_results_', suffix='.tmp', delete=False) as file:
            temporary = Path(file.name)
            file.write(output + '\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def search(model, max_states: int, max_depth: int, interval: float):
    started = last = time.monotonic()
    states = [(model.initial_state, -1, None, 0)]
    visited = {model.initial_state}
    queue = deque([0])
    expanded = 0
    peak_queue = len(queue)
    truncated = False
    progress = False

    def finish(result):
        if progress:
            print('\r\033[K', end='', file=sys.stderr, flush=True)
        result.update(expanded_states=expanded, visited_states=len(visited),
                      peak_queue_states=peak_queue, search_seconds=round(time.monotonic()-started, 3))
        return result

    while queue:
        index = queue.popleft()
        state, _, _, depth = states[index]
        if depth >= max_depth:
            truncated = True
            continue
        expanded += 1
        now = time.monotonic()
        if interval and now-last >= interval:
            if sys.stderr.isatty():
                print(f'\rProgress: expanded={expanded} visited={len(visited)} queued={len(queue)} depth={depth} speed={expanded/(now-started):.0f} nodes/s', end='\033[K', file=sys.stderr, flush=True)
                progress = True
            last = now
        for action in model.actions(state):
            if not allowed_action(action):
                continue
            next_state, outcome = model.transition(state, action)
            if outcome == 'win':
                actions = [action]
                cursor = index
                while states[cursor][1] != -1:
                    _, parent, prior, _ = states[cursor]
                    actions.append(prior)
                    cursor = parent
                actions.reverse()
                search_seconds = round(time.monotonic()-started, 3)
                try:
                    verified = bool(model.replay(actions))
                except Exception as exc:
                    return finish({'status': 'unknown', 'reason': 'replay_error', 'detail': str(exc), 'actions': actions, 'replay_verified': False})
                result = finish({'status': 'solved' if verified else 'unknown',
                                 'reason': 'engine_replay_verified' if verified else 'engine_replay_mismatch',
                                 'actions': actions, 'solution_depth': len(actions),
                                 'replay_verified': verified})
                result['search_seconds'] = search_seconds
                return result
            if outcome == 'lose':
                continue
            if outcome != 'continue':
                raise ValueError(f'Invalid transition outcome: {outcome!r}')
            if next_state not in visited:
                if len(queue) >= max_states:
                    return finish({'status': 'unknown', 'reason': 'queue_limit'})
                visited.add(next_state)
                states.append((next_state, index, action, depth+1))
                queue.append(len(states)-1)
                peak_queue = max(peak_queue, len(queue))
    return finish({'status': 'unknown', 'reason': 'depth_limit' if truncated else 'search_exhausted_without_proof'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter', type=Path, required=True, help='Python file implementing the model adapter')
    p.add_argument('--level', type=int, default=1, help='Level number starting at 1')
    p.add_argument('--max-states', type=int, default=1000000, help='Maximum number of states simultaneously waiting in the BFS queue')
    p.add_argument('--max-depth', type=int, default=100)
    p.add_argument('--progress-interval', type=float, default=1.0, help='Seconds; 0 disables progress')
    a = p.parse_args()
    if a.level < 1 or a.max_states < 1 or a.max_depth < 0 or a.progress_interval < 0:
        p.error('Invalid search parameters')
    try:
        model = load_adapter(a.adapter).create_model(a.level)
        result = search(model, a.max_states, a.max_depth, a.progress_interval)
    except Exception as exc:
        print(json.dumps({'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}, indent=2))
        return 2
    result['level'] = a.level
    result['adapter'] = str(a.adapter)
    try:
        save_result(a.adapter.resolve().parent / 'bfs_results.json', a.level, result)
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({'status': 'error', 'reason': f'Cannot save results: {exc}',
                          'search_result': result}, indent=2))
        return 2
    output = json.dumps(result, indent=2)
    if 'actions' in result:
        multiline = json.dumps(result['actions'], indent=2).replace('\n', '\n  ')
        output = output.replace(multiline, json.dumps(result['actions']))
    print(output)
    return 0 if result['status'] == 'solved' else 1


if __name__ == '__main__':
    raise SystemExit(main())
