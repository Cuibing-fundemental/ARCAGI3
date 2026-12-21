"""Depth-limited and iterative-deepening search using model_bfs adapters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from model_bfs import allowed_action, load_adapter, save_result


def search(model, max_states: int, max_depth: int, interval: float = 1.0,
           mode: str = 'iddfs', pruning: str = 'depth', depth_step: int = 10) -> dict:
    """Search with a cumulative expansion limit and configurable state pruning."""
    if (max_states < 1 or max_depth < 0 or interval < 0 or
            mode not in ('dls', 'iddfs') or pruning not in ('path', 'depth') or depth_step < 1):
        raise ValueError('Invalid search parameters')
    started = last = time.monotonic()
    expanded = 0
    peak_path_states = 1
    peak_recorded_states = 1
    progress = False
    depth_limit = 0
    previous_completed_limit = None

    def finish(status, reason, **extra):
        if progress:
            print('\r\033[K', end='', file=sys.stderr, flush=True)
        return dict(status=status, reason=reason, mode=mode, depth_limit=depth_limit,
                    max_depth=max_depth, max_states=max_states, pruning=pruning,
                    depth_step=depth_step if mode == 'iddfs' else None,
                    previous_completed_limit=previous_completed_limit,
                    expanded_states=expanded, peak_path_states=peak_path_states,
                    peak_recorded_states=peak_recorded_states,
                    search_seconds=round(time.monotonic() - started, 3), **extra)

    if mode == 'iddfs':
        limits = list(range(depth_step, max_depth + 1, depth_step))
        if not limits or limits[-1] != max_depth:
            limits.append(max_depth)
    else:
        limits = (max_depth,)
    for depth_limit in limits:
        path_states = {model.initial_state}
        best_depth = {model.initial_state: 0} if pruning == 'depth' else None
        path_actions = []
        # Each entry holds a state and its unconsumed actions; None means unexpanded.
        stack = [[model.initial_state, None]]
        cutoff = False
        while stack:
            state, actions = stack[-1]
            depth = len(path_actions)
            if actions is None:
                if depth >= depth_limit:
                    cutoff = True
                    path_states.remove(state)
                    stack.pop()
                    if path_actions:
                        path_actions.pop()
                    continue
                if expanded >= max_states:
                    return finish('unknown', 'state_limit')
                expanded += 1
                now = time.monotonic()
                if interval and now - last >= interval:
                    if sys.stderr.isatty():
                        print(f'\rProgress: expanded={expanded} depth={depth} limit={depth_limit} '
                              f'speed={expanded/(now-started):.0f} nodes/s',
                              end='\033[K', file=sys.stderr, flush=True)
                        progress = True
                    last = now
                actions = (action for action in model.actions(state) if allowed_action(action))
                stack[-1][1] = actions
            try:
                action = next(actions)
            except StopIteration:
                path_states.remove(state)
                stack.pop()
                if path_actions:
                    path_actions.pop()
                continue
            successor, outcome = model.transition(state, action)
            if outcome == 'win':
                solution = [*path_actions, action]
                search_seconds = round(time.monotonic() - started, 3)
                try:
                    verified = bool(model.replay(solution))
                except Exception as exc:
                    return finish('unknown', 'replay_error', detail=str(exc),
                                  actions=solution, replay_verified=False)
                result = finish('solved' if verified else 'unknown',
                                'engine_replay_verified' if verified else 'engine_replay_mismatch',
                                actions=solution, solution_depth=len(solution), replay_verified=verified)
                result['search_seconds'] = search_seconds
                return result
            if outcome == 'lose':
                continue
            if outcome != 'continue':
                raise ValueError(f'Invalid transition outcome: {outcome!r}')
            successor_depth = depth + 1
            if successor not in path_states and (best_depth is None or
                                                  successor_depth < best_depth.get(successor, float('inf'))):
                if best_depth is not None:
                    best_depth[successor] = successor_depth
                    peak_recorded_states = max(peak_recorded_states, len(best_depth))
                path_states.add(successor)
                path_actions.append(action)
                stack.append([successor, None])
                peak_path_states = max(peak_path_states, len(path_states))
        if not cutoff:
            return finish('unknown', 'search_exhausted_without_proof')
        previous_completed_limit = depth_limit
    return finish('unknown', 'depth_limit')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True, help='Python model adapter')
    parser.add_argument('--level', type=int, default=1, help='Level number starting at 1')
    parser.add_argument('--mode', choices=('dls', 'iddfs'), default='iddfs')
    parser.add_argument('--pruning', choices=('depth', 'path'), default='depth',
                        help='Depth dominance table (default), or path-only cycle detection')
    parser.add_argument('--depth-step', type=int, default=10,
                        help='Depth increment for iterative deepening (default: 10)')
    parser.add_argument('--max-states', type=int, default=1000000,
                        help='Maximum expansions across all iterations')
    parser.add_argument('--max-depth', type=int, default=100, help='Maximum action depth')
    parser.add_argument('--progress-interval', type=float, default=1.0,
                        help='Seconds between progress updates; 0 disables progress')
    args = parser.parse_args()
    if (args.level < 1 or args.max_states < 1 or args.max_depth < 0 or
            args.progress_interval < 0 or args.depth_step < 1):
        parser.error('Invalid search parameters')
    try:
        model = load_adapter(args.adapter).create_model(args.level)
        result = search(model, args.max_states, args.max_depth, args.progress_interval,
                        args.mode, args.pruning, args.depth_step)
        result.update(level=args.level, adapter=str(args.adapter))
        save_result(args.adapter.resolve().parent / f'{args.mode}_results.json', args.level, result)
    except Exception as exc:
        print(json.dumps({'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}, indent=2))
        return 2
    output = json.dumps(result, indent=2)
    if 'actions' in result:
        multiline = json.dumps(result['actions'], indent=2).replace('\n', '\n  ')
        output = output.replace(multiline, json.dumps(result['actions']))
    print(output)
    return 0 if result['status'] == 'solved' else 1


if __name__ == '__main__':
    raise SystemExit(main())
