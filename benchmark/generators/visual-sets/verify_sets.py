"""Validate official-length courses with BFS and native ARC engine replay."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
sys.path.insert(0, str(ROOT.parent / "visual-pilots"))
from register_courses import course_folder
from pipeline_new.common import digest, file_hash, load_module, read_json
from arcengine import ActionInput, GameAction
from pipeline_new.game_base import checked_search_actions
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.validation import specifications

COUNTS = read_json(ROOT / "official_counts.json")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def bfs(domain, level, optimizer=None, limit=500000):
    state = domain.initial_game(level, 0)
    actions = getattr(optimizer, "actions", checked_search_actions)
    key = getattr(optimizer, "key", None)
    if key is None:
        try:
            hash(state)
            key = lambda state: state
        except TypeError:
            key = lambda state: digest(domain.serialize_state(state))
    seen = {key(state)}
    queue = deque([(state, -1)])
    parents = []
    expanded = 0
    while queue and expanded < limit:
        state, parent = queue.popleft()
        expanded += 1
        for action in actions(domain, state):
            child = domain.transition(state, action)
            if domain.is_goal(child):
                path = [action]
                while parent != -1:
                    parent, previous = parents[parent]
                    path.append(previous)
                return path[::-1], expanded
            if domain.is_terminal(child):
                continue
            identity = key(child)
            if identity not in seen:
                seen.add(identity)
                queue.append((child, len(parents)))
                parents.append((parent, action))
    raise ValueError(f"{level['id']}: no solution after {expanded} BFS expansions (limit {limit})")


def frame_hash(view):
    return hashlib.sha256(bytes(value for row in view["pixels"] for value in row)).hexdigest()


def native_replay(domain, adapter, level, actions):
    game = checked_game(adapter, domain, [level], 0)
    def reset():
        response = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        return engine_view(game, adapter, domain, response)
    start = reset()
    hashes = [frame_hash(start)]
    state = domain.initial_game(level, 0)
    if start["engine_state"] != "NOT_FINISHED" or domain.is_terminal(state):
        raise ValueError("Map must begin with an active puzzle")
    for i, action in enumerate(actions, 1):
        state = domain.transition(state, action)
        view = checked_action(game, adapter, domain, state, action)
        expected = "WIN" if i == len(actions) else "NOT_FINISHED"
        if view["engine_state"] != expected:
            raise ValueError(f"{level['id']}: unexpected native state at input {i}")
        hashes.append(frame_hash(view))
    if not domain.is_goal(state) or game._score != 1 or reset() != start:
        raise ValueError(f"{level['id']}: native WIN/RESET verification failed")
    return hashes


def run(game, only=None):
    folder = ROOT / game
    source = course_folder(game)
    ctx = {"game_id": game, "stage": 7, "work": str(folder),
           "inputs": {str(i): str(source / f"stage{i}") for i in range(1, 7)},
           "require_course_visual": True, "require_visual_assets": True,
           "require_reference_contract": True, "require_search_actions": True, "require_traced_game": True}
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, schema, _ = specifications(ctx)
    result = validate({**ctx, "stage": 3, "work": str(source / "stage3")})
    if result["differing_pixels"] != [0, 0] or not result["region_changed_pixels"]:
        raise ValueError("Official visual reference did not pass")
    optimizer_path = folder / "search.py"
    optimizer = load_module(optimizer_path) if optimizer_path.is_file() else None
    files = [Path(__file__), source/"stage2/game.py", source/"stage3/adapter.py", source/"stage1/visual_assets.json"]
    if optimizer:
        files.append(optimizer_path)
    version = digest([file_hash(path) for path in files])
    sets = read_json(folder / "sets.json")["sets"]
    if [s["id"] for s in sets] != ["a", "b", "c"] or any(len(s["levels"]) != COUNTS[game] for s in sets):
        raise ValueError(f"Expected three sets of {COUNTS[game]} levels")
    maps = [level for course in sets for level in course["levels"]]
    def content(level):
        return digest({k:v for k,v in level.items() if k != "id"})
    if len({content(level) for level in maps}) != len(maps):
        raise ValueError("Repeated map content across sets")
    originals = read_json(source / "stage5/course.json")["levels"]
    if not {digest(m) for m in originals} <= {digest(m) for m in maps}:
        raise ValueError("An accepted map is missing or changed")
    for course in sets:
        sid = course["id"]
        if only and sid != only:
            continue
        rows = []
        for level in course["levels"]:
            key = digest((version, level))
            cache = folder / "checks" / (key + ".json")
            if cache.exists():
                row = read_json(cache)
            else:
                schema.validate(level)
                if errors := domain.validate_level(level):
                    raise ValueError(f"{level['id']}: {errors}")
                actions, expanded = bfs(domain, level, optimizer)
                hashes = native_replay(domain, adapter, level, actions)
                row = dict(id=level["id"], map_hash=digest(level), bfs_steps=len(actions), actions=actions,
                           expanded=expanded, frame_hashes=hashes, native_win=True, native_reset=True)
                save(cache, row)
            rows.append(row)
            print(game, sid, row["id"], row["bfs_steps"], flush=True)
        depths = [r["bfs_steps"] for r in rows]
        if depths != sorted(depths) or len(set(depths)) < 3:
            raise ValueError(f"{game}/{sid}: reorder or revise progression {depths}")
        save(folder / f"verified-{sid}.json", dict(id=sid, levels=rows, differing_pixels=result["differing_pixels"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=COUNTS)
    parser.add_argument("--set", choices=("a","b","c"))
    args = parser.parse_args()
    run(args.game, args.set)
