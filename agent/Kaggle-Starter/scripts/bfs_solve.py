#!/usr/bin/env python3
"""Search an ARC engine game level with breadth-first search.

The game must expose a no-argument ARCBaseGame subclass and support deepcopy and
pickle. Inactive levels and clean level templates are shared and checked for
mutation. The current level and other mutable game state are copied. Click
actions are excluded. Search bounds and state-key assumptions mean that failure
to find a path is not a proof that a level is unsolvable.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import pickle
import sys
import time
from collections import deque
from pathlib import Path

from arcengine import ARCBaseGame, ActionInput, GameAction, GameState
from arcengine.base_game import MAX_FRAME_PER_ACTION
from model_bfs import allowed_action, save_result


def load_game(path: Path, class_name: str | None) -> ARCBaseGame:
    path = path.resolve()
    if path.is_dir():
        metadata_path = path / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig")) if metadata_path.exists() else {}
        name = metadata.get("game_id", path.parent.name).split("-")[0]
        path = path / f"{name}.py"
        class_name = class_name or metadata.get("class_name")
    if not path.is_file():
        raise ValueError(f"Game source does not exist: {path}")
    module_name = "bfs_game_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load game: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    classes = [obj for _, obj in inspect.getmembers(module, inspect.isclass)
               if obj is not ARCBaseGame and issubclass(obj, ARCBaseGame)
               and obj.__module__ == module_name]
    if class_name:
        classes = [cls for cls in classes if cls.__name__ == class_name]
    if len(classes) != 1:
        raise ValueError(f"Expected one game class; found {[cls.__name__ for cls in classes]}. Use --class-name.")
    return classes[0]()


class LevelResources:
    """Share declared static resources and check that they remain unchanged."""

    def __init__(self, game: ARCBaseGame) -> None:
        objects = list(game._clean_levels) + [
            level for index, level in enumerate(game._levels)
            if index != game._current_level_index
        ]
        get_static = getattr(game, "bfs_static_resources", None)
        if get_static is not None:
            objects.extend(get_static())
        self.objects = list({id(obj): obj for obj in objects}.values())
        self.ids = {id(obj): index for index, obj in enumerate(self.objects)}
        self.digest = self._digest()

    def _digest(self) -> bytes:
        return hashlib.sha256(pickle.dumps(self.objects, protocol=pickle.HIGHEST_PROTOCOL)).digest()

    def check(self) -> None:
        if self._digest() != self.digest:
            raise RuntimeError("Game modified a shared static resource; check its resource classification")

    def clone(self, game: ARCBaseGame) -> ARCBaseGame:
        return copy.deepcopy(game, {id(obj): obj for obj in self.objects})

    def dumps_dynamic(self, game: ARCBaseGame) -> bytes:
        resources = self

        class DynamicPickler(pickle.Pickler):
            def persistent_id(self, obj):
                index = resources.ids.get(id(obj))
                return ("level_resource", index) if index is not None else None

        stream = io.BytesIO()
        DynamicPickler(stream, protocol=pickle.HIGHEST_PROTOCOL).dump(game)
        return stream.getvalue()


def fingerprint(game: ARCBaseGame, resources: LevelResources) -> bytes:
    # These are engine bookkeeping, not a guaranteed complete game-independent
    # equivalence relation. A game may deliberately inspect the action count.
    count, action = game._action_count, game._action
    try:
        game._action_count = 0
        game._action = ActionInput()
        return hashlib.sha256(resources.dumps_dynamic(game)).digest()
    finally:
        game._action_count, game._action = count, action


def perform(game: ARCBaseGame, action_id: int) -> None:
    # Follow ARCBaseGame.perform_action's update loop without rendering frames.
    game._full_reset = False
    if game._state in (GameState.GAME_OVER, GameState.WIN):
        return
    game._set_action(ActionInput(id=GameAction.from_id(action_id)))
    count = 0
    while not game.is_action_complete():
        if count > MAX_FRAME_PER_ACTION:
            raise ValueError("Action took too many frames")
        count += 1
        if game._next_level:
            game._really_set_next_level()
        else:
            game.step()


def search(initial: ARCBaseGame, max_depth: int, max_states: int, progress_interval: float = 1.0) -> dict:
    initial_score = initial._score
    actions = [n for n in initial._available_actions
               if n != 0 and allowed_action(n) and GameAction.from_id(n).is_simple()]
    if not actions:
        return {"status": "unknown", "reason": "no_supported_simple_actions"}
    resources = LevelResources(initial)
    nodes = [(initial, -1, None, 0)]
    queue = deque([0])
    visited = {fingerprint(initial, resources)}
    expanded = 0
    truncated = False
    started = time.monotonic()
    last_report = started
    progress_width = 0

    def clear_progress() -> None:
        nonlocal progress_width
        if progress_width:
            print("\r" + " " * progress_width + "\r", end="", file=sys.stderr, flush=True)
            progress_width = 0
    while queue:
        idx = queue.popleft()
        game, _, _, depth = nodes[idx]
        if depth >= max_depth:
            truncated = True
            continue
        if expanded >= max_states:
            clear_progress()
            return {"status": "unknown", "reason": "state_limit", "expanded_states": expanded, "visited_states": len(visited)}
        expanded += 1
        now = time.monotonic()
        if progress_interval > 0 and now - last_report >= progress_interval:
            elapsed = now - started
            message = (
                f"Progress: expanded={expanded} visited={len(visited)} "
                f"queued={len(queue)} depth={depth} "
                f"speed={expanded / elapsed:.1f} nodes/s elapsed={elapsed:.1f}s"
            )
            if sys.stderr.isatty():
                print("\r" + message.ljust(progress_width), end="", file=sys.stderr, flush=True)
                progress_width = len(message)
            last_report = now
        for action in actions:
            child = resources.clone(game)
            perform(child, action)
            resources.check()
            if child._score > initial_score or child._state == GameState.WIN:
                path = [action]
                cursor = idx
                while nodes[cursor][1] != -1:
                    _, parent, prior_action, _ = nodes[cursor]
                    path.append(prior_action)
                    cursor = parent
                path.reverse()
                replay = resources.clone(initial)
                for replay_action in path:
                    perform(replay, replay_action)
                    resources.check()
                if replay._score <= initial_score and replay._state != GameState.WIN:
                    raise RuntimeError("Candidate path did not replay successfully")
                clear_progress()
                return {"status": "solved", "actions": path, "action_count": len(path), "solution_depth": len(path), "expanded_states": expanded, "visited_states": len(visited), "replay_verified": True}
            if child._state == GameState.GAME_OVER:
                continue
            key = fingerprint(child, resources)
            if key not in visited:
                visited.add(key)
                nodes.append((child, idx, action, depth + 1))
                queue.append(len(nodes) - 1)
    clear_progress()
    return {"status": "unknown", "reason": "depth_limit" if truncated else "search_exhausted_without_proof", "expanded_states": expanded, "visited_states": len(visited)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Game version directory or Python source file")
    parser.add_argument("--class-name", help="Name of the ARCBaseGame subclass")
    parser.add_argument("--level", type=int, default=1, help="Level number, starting at 1")
    parser.add_argument("--max-depth", type=int, default=100, help="Maximum number of actions")
    parser.add_argument("--max-states", type=int, default=10000, help="Maximum expanded states")
    parser.add_argument("--progress-interval", type=float, default=1.0, help="Progress interval in seconds; 0 disables progress")
    args = parser.parse_args()
    if args.level < 1 or args.max_depth < 0 or args.max_states < 1 or args.progress_interval < 0:
        parser.error("--level and --max-states must be positive; --max-depth and --progress-interval must be non-negative")
    try:
        game = load_game(args.game, args.class_name)
        game.set_level(args.level - 1)
        search_started = time.monotonic()
        result = search(game, args.max_depth, args.max_states, args.progress_interval)
        result["search_seconds"] = round(time.monotonic() - search_started, 3)
    except Exception as exc:
        print(json.dumps({"status": "error", "reason": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 2
    result["game"] = str(args.game)
    result["level"] = args.level
    result["excluded_actions"] = [6, 7]
    result_dir = args.game.resolve() if args.game.is_dir() else args.game.resolve().parent
    try:
        save_result(result_dir / "bfs_results.json", args.level, result)
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"status": "error", "reason": f"Cannot save results: {exc}",
                          "search_result": result}, indent=2))
        return 2
    output = json.dumps(result, indent=2)
    if "actions" in result:
        multiline_actions = json.dumps(result["actions"], indent=2)
        indented_actions = multiline_actions.replace("\n", "\n  ")
        output = output.replace(indented_actions, json.dumps(result["actions"]))
    print(output)
    return 0 if result["status"] == "solved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
