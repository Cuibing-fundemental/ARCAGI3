"""Measure candidate depths before the shared native verification."""
from collections import deque
from pathlib import Path

from pipeline_new.common import ROOT, load_module, read_json
from pipeline_new.validation import specifications


HERE = Path(__file__).resolve().parent
GAME = HERE.name
COURSE = ROOT / ".local" / "visual-courses" / GAME


def fingerprint(state):
    if GAME == "cd82":
        return state.panel, state.station, state.selected
    return state.lengths, tuple((token.carrier, token.offset) for token in state.tokens), state.bridge_feedback


def shortest(domain, level):
    initial = domain.initial_game(level, 0)
    queue = deque([(initial, 0)])
    seen = {fingerprint(initial)}
    while queue:
        state, depth = queue.popleft()
        if domain.is_goal(state):
            return depth
        for action in domain.search_actions(state):
            after = domain.transition(state, action)
            key = fingerprint(after)
            if not domain.is_terminal(after) or domain.is_goal(after):
                if key not in seen:
                    seen.add(key)
                    queue.append((after, depth + 1))
    return None


if __name__ == "__main__":
    ctx = {"stage": 7, "game_id": GAME, "work": str(HERE),
           "inputs": {"1": str(COURSE / "stage1"), "2": str(COURSE / "stage2")}}
    maps = specifications(ctx)[2]
    game = load_module(COURSE / "stage2" / "game.py").create_game()
    for group in read_json(HERE / "sets.json")["sets"]:
        depths = []
        for level in group["levels"]:
            maps.validate(level)
            if errors := game.validate_level(level):
                raise ValueError(f"{level['id']}: {errors}")
            depths.append(shortest(game, level))
            print(f"{group['id']} {level['id']} {depths[-1]}", flush=True)
        if None in depths or depths != sorted(depths):
            raise ValueError(f"Invalid depth progression for set {group['id']}: {depths}")
