"""Run shared validation and original-course tests without model API calls."""
import argparse
from pathlib import Path
import shutil

from pipeline_new.actions import action_kind, encoding_for, read_actions, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import (
    audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate,
)
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications


PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/cn04/2fe56bfb"


def stage(number):
    directory = PILOT / f"stage{number}"
    directory.mkdir(exist_ok=True)
    return directory


def context(number):
    ctx = {"stage": number, "game_id": "cn04", "work": str(stage(number)),
           "inputs": {str(i): str(stage(i)) for i in range(1, number)},
           "require_course_visual": True, "require_visual_assets": True,
           "require_search_actions": True, "require_traced_game": True}
    if number == 1:
        ctx["source_root"] = str(SOURCE)
    return ctx


def check(number, **extra):
    result = validate(context(number))
    write_json(stage(number) / "check_result.json", {**result, **extra})
    print(f"Stage {number}: {result['status']}.", flush=True)
    return result


def calibrate():
    extract = load_module(stage(1) / "extract_source.py")
    source_file = SOURCE / "cn04.py"
    extract.extract(source_file, stage(1))
    check(1, source_sha256=file_hash(source_file))
    contract = load_module(stage(2) / "author_contract.py")
    contract.write_protocol(extract.RULES)
    contract.write_examples()
    layout = read_json(stage(1) / "visual_probe_layout.json")
    write_json(stage(2) / "visual_probe_map.json", contract.convert_reference(layout))
    check(2)
    for name in ("visual_assets.json", "SOURCE-LICENSE-MIT.txt"):
        shutil.copyfile(stage(1) / name, stage(3) / name)
    result = check(3)
    print(f"Full source parity passed. {result['region_changed_pixels']} pixels changed in the probe region.", flush=True)


def reset(engine, adapter, domain):
    from arcengine import ActionInput, GameAction

    frame = engine.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    return engine_view(engine, adapter, domain, frame)


def verify_course():
    package = load_module(stage(5) / "build_course.py").build()
    levels = package["levels"]
    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, maps, _ = specifications(ctx)
    metrics, replays = [], []
    for level, expected_rules in zip(levels, package["required_rules"], strict=True):
        maps.validate(level)
        errors = domain.validate_level(level)
        if errors:
            raise ValueError(f"Invalid course board {level['id']}: {errors}")
        identifier = level["id"]
        search = prefix_bfs(domain, level, max_expansions=200_000, max_seconds=120)
        if search["status"] != "candidate":
            raise ValueError(f"Search failed for {identifier}: {search}")
        actions = search.pop("actions")
        path = stage(6) / f"{identifier}.bin"
        write_actions(path, actions, wide=True)
        if metrics and len(actions) <= metrics[-1]["action_count"]:
            raise ValueError("Expected strictly increasing shortest-path lengths throughout the course.")
        record = {**search, "id": identifier, "action_count": len(actions), "actions_file": path.name,
                  "action_encoding": encoding_for(actions, wide=True), "path_sha256": file_hash(path)}
        metrics.append(record)
        game = checked_game(adapter, domain, [level], 0)
        before = reset(game, adapter, domain)
        frames = [{**before, "arc_input": {"id": 0, "data": {}}}]
        state = domain.initial_game(level, 0)
        audits, events = [], set()
        for index, action in enumerate(read_actions(path, len(actions))):
            audits.append({"after_actions": index, **audit_search_actions(domain, state)})
            outcome = transition_outcome(domain, state, action)
            state = outcome.state
            events.update(outcome.events)
            frames.append(checked_action(game, adapter, domain, state, action))
        if game._state.value != "WIN" or game._score != 1 or not set(expected_rules) <= events:
            raise ValueError(f"Native replay failed the lesson for {identifier}: {sorted(events)}")
        if reset(game, adapter, domain) != before:
            raise ValueError(f"Native reset did not restore {identifier}.")
        replays.append({"id": identifier, "frames": frames, "engine_state": "WIN", "reset": "passed",
                        "action_count": len(actions), "click_count": sum(action_kind(i) == 6 for i in actions),
                        "covered_rules": sorted(events), "click_audits": audits})
        print(f"{identifier}: {len(actions)} actions, {search['expanded_nodes']} nodes, native WIN and RESET.", flush=True)
    write_json(stage(5) / "course.json", {"title": package["title"], "levels": levels})
    write_json(stage(6) / "search_results.json", {"status": "passed", "levels": metrics})
    write_json(stage(7) / "replay_results.json", {"status": "passed", "model_api_requests": 0, "levels": replays})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    calibrate()
    if not args.calibration_only:
        check(4)
        verify_course()


if __name__ == "__main__":
    main()
