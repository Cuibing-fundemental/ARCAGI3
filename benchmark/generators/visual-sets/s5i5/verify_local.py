"""Validate and replay each S5I5 set level with its ordinary adapter."""

from collections import deque
from pathlib import Path

from pipeline_new.actions import write_actions
from pipeline_new.common import load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import checked_action, checked_game, engine_view
from pipeline_new.validation import specifications

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1] / "visual-pilots" / "s5i5"
PILOT_RUNNER = load_module(PILOT / "run_pilot.py")


def shortest(domain, level):
    initial = domain.initial_game(level, 0)
    actions = domain.search_actions(initial)
    start_key = (initial.beams, initial.payloads)
    visited = {start_key}
    queue = deque([(initial, ())])
    expanded = 0
    while queue:
        state, prefix = queue.popleft()
        expanded += 1
        for action in actions:
            successor = transition_outcome(domain, state, action).state
            if domain.is_goal(successor):
                return (*prefix, action), expanded, len(visited)
            if domain.is_terminal(successor):
                continue
            # A geometry reached sooner has every available move and more remaining budget.
            key = (successor.beams, successor.payloads)
            if key not in visited:
                visited.add(key)
                queue.append((successor, (*prefix, action)))
    raise ValueError(f"Search exhausted on {level['id']} after {expanded} states")


def main():
    from arcengine import ActionInput, GameAction

    domain = load_module(PILOT / "stage2/game.py").create_game()
    adapter = load_module(PILOT / "stage3/adapter.py")
    _, _, maps, _ = specifications(PILOT_RUNNER.ctx(7))
    reset = ActionInput(id=GameAction.RESET)
    search_rows, replay_rows = [], []
    for set_spec in read_json(ROOT / "sets.json")["sets"]:
        lengths = []
        for level in set_spec["levels"]:
            maps.validate(level)
            errors = domain.validate_level(level)
            if errors:
                raise ValueError(f"{level['id']}: {errors}")
            actions, expanded, visited = shortest(domain, level)
            lengths.append(len(actions))
            filename = f"paths/{level['id']}.bin"
            write_actions(ROOT / filename, actions, wide=True)
            search_rows.append({"set_id": set_spec["id"], "id": level["id"], "action_count": len(actions),
                                "expanded_nodes": expanded, "visited_nodes": visited, "action_file": filename})
            engine = checked_game(adapter, domain, [level], 0)
            state = domain.initial_game(level, 0)
            initial = engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True))
            frames = [initial]
            for action in actions:
                outcome = transition_outcome(domain, state, action)
                frames.append(checked_action(engine, adapter, domain, outcome.state, action))
                state = outcome.state
            if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state):
                raise ValueError(f"Real ARC transition mismatch: {level['id']}")
            restored = engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True))
            if restored != initial:
                raise ValueError(f"Real ARC reset mismatch: {level['id']}")
            replay_rows.append({"set_id": set_spec["id"], "id": level["id"], "frames": frames,
                                "engine_state": "WIN", "reset": "passed"})
            print(f"{set_spec['id']} {level['id']}: {len(actions)} native actions, {expanded} expansions, WIN and RESET.",
                  flush=True)
        print(f"Set {set_spec['id']} shortest paths: {lengths}.", flush=True)
    write_json(ROOT / "search_results.json", {"levels": search_rows})
    write_json(ROOT / "replay_results.json", {"levels": replay_rows, "model_api_requests": 0})
    for set_id in dict.fromkeys(row["set_id"] for row in search_rows):
        lengths = [row["action_count"] for row in search_rows if row["set_id"] == set_id]
        if len(lengths) != 8 or lengths != sorted(lengths):
            raise ValueError(f"Set {set_id} is out of order: {lengths}")


if __name__ == "__main__":
    main()
