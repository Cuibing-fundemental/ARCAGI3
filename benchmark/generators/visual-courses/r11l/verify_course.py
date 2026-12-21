"""Re-run official visual acceptance, then validate and replay both new courses."""
import argparse
from pathlib import Path
import runpy
import shutil

from pipeline_new.actions import action_kind, encoding_for, read_actions, write_actions
from pipeline_new.common import ROOT, digest, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import checked_search_actions, encode_click, transition_outcome
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications


HOME = Path(__file__).resolve().parents[1]
VERSION = {"r11l": "495a7899", "ar25": "0c556536"}


def context(game, stage):
    root = HOME / game
    result = {"stage": stage, "game_id": game, "work": str(root / f"stage{stage}"),
              "inputs": {str(i): str(root / f"stage{i}") for i in range(1, stage)},
              "require_course_visual": True, "require_visual_assets": True,
              "require_reference_contract": True, "require_search_actions": True,
              "require_traced_game": True, "reference_preview": False}
    if stage == 1:
        result["source_root"] = str(ROOT.parent / "Kaggle-Starter/environment_files/official" / game / VERSION[game])
    return result


def calibrate(game, first):
    root = HOME / game
    if game == "r11l":
        pilot = load_module(root / "run_visual_pilot.py")
        pilot.capture()
        pilot.bind_fixture()
        pilot.author_schema_and_cases(first)
        write_json(root / "stage2/check_result.json", validate(context(game, 2)))
        ctx = context(game, 7)
        pilot.verify_reference(load_game(ctx), load_adapter(ctx))
        return

    runpy.run_path(str(root / "stage1/extract_assets.py"))
    source = Path(context(game, 1)["source_root"]) / "ar25.py"
    header = source.read_text(encoding="utf-8").split("\n\n", 1)[0]
    notice = "\n".join(line.removeprefix("#").removeprefix(" ") for line in header.splitlines())
    (root / "stage1/SOURCE_LICENSE.txt").write_text(notice + "\n", encoding="utf-8")
    for stage in (1, 2, 3):
        if stage == 2:
            runpy.run_path(str(root / "stage2/convert_probe.py"))
        if stage == 3:
            shutil.copyfile(root / "stage1/visual_assets.json", root / "stage3/visual_assets.json")
        result = validate(context(game, stage))
        write_json(root / f"stage{stage}/check_result.json", result)


def click_effects(domain, state):
    representatives = {transition_outcome(domain, state, action)
                       for action in checked_search_actions(domain, state) if action_kind(action) == 6}
    actual = {transition_outcome(domain, state, encode_click(x, y))
              for y in range(64) for x in range(64)}
    if representatives != actual:
        raise ValueError("The concrete search clicks missed a state or rule effect.")
    return {"inputs": 4096, "distinct_effects": len(actual), "missing_effects": 0}


def reset(game, adapter, domain):
    from arcengine import ActionInput, GameAction

    native = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    return engine_view(game, adapter, domain, native)


def replay(level, domain, adapter, actions):
    game = checked_game(adapter, domain, [level], 0)
    start = reset(game, adapter, domain)
    state = domain.initial_game(level, 0)
    if domain.is_terminal(state) or start["engine_state"] != "NOT_FINISHED":
        raise ValueError(f"{level['id']} did not reset into an active puzzle.")
    frames = [{**start, "arc_input": {"id": 0, "data": {}}}]
    audits, events = [], set()
    for index, action in enumerate(actions):
        audits.append({"before_action": index + 1, **click_effects(domain, state)})
        outcome = transition_outcome(domain, state, action)
        events.update(outcome.events)
        state = outcome.state
        frames.append(checked_action(game, adapter, domain, state, action))
        if index + 1 < len(actions) and frames[-1]["engine_state"] != "NOT_FINISHED":
            raise ValueError("The engine terminated before the last searched input.")
    if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state) or game._score != 1:
        raise ValueError(f"{level['id']} did not reach a real WIN.")
    if reset(game, adapter, domain) != start:
        raise ValueError(f"{level['id']} did not reset to its complete starting frame and state.")
    return {"id": level["id"], "action_count": len(actions), "frames": frames, "reset": "passed",
            "engine_state": "WIN", "click_count": sum(action_kind(action) == 6 for action in actions),
            "covered_rules": sorted(events), "click_audits": audits}


def verify(game_id):
    root = HOME / game_id
    original_path = root / "stage5/pilot_level.json"
    live = HOME.parent / "visual-pilots" / game_id / "stage5/level.json"
    if file_hash(original_path) != file_hash(live):
        raise ValueError("The preserved first map no longer matches the validated original.")
    first = read_json(original_path)
    calibrate(game_id, first)
    visual = read_json(root / "stage3/check_result.json")
    if visual["differing_pixels"] != [0, 0] or visual["region_changed_pixels"] < 1:
        raise ValueError("Official visual calibration failed.")
    print(f"{game_id}: official reset and input frames match, {visual['region_changed_pixels']} changed region pixels.",
          flush=True)
    course = load_module(root / "stage5/build_course.py").build(first)
    if digest(read_json(live)) != digest(course["levels"][0]):
        raise ValueError("The course builder changed the preserved first map.")
    ctx = context(game_id, 7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, maps, _ = specifications(ctx)
    searches, replays = [], []
    for level in course["levels"]:
        maps.validate(level)
        if (errors := domain.validate_level(level)) or maps.exposed_rules(level) != set(domain.exposed_rules(level)):
            raise ValueError(f"{level['id']}: invalid map or rule exposure: {errors}")
        print(f"{game_id}: searching {level['id']}.", flush=True)

        def report_search(status):
            if status["expanded_nodes"] % 5000 == 0:
                print(f"{game_id}: {level['id']} expanded {status['expanded_nodes']} nodes.", flush=True)

        result = prefix_bfs(domain, level, max_expansions=250_000, max_seconds=330,
                            progress=report_search)
        if result["status"] != "candidate" or not result["search_actions_complete"]:
            raise ValueError(f"Failed to find a shortest path for {level['id']}: {result}")
        actions = result.pop("actions")
        if searches and len(actions) <= searches[-1]["action_count"]:
            raise ValueError("Expected strictly increasing shortest solution depths.")
        binary = root / "stage6" / (level["id"] + ".bin")
        write_actions(binary, actions, wide=True)
        searches.append({"id": level["id"], "action_count": len(actions), **result,
                         "actions_file": binary.name, "actions_sha256": file_hash(binary),
                         "action_encoding": encoding_for(actions, wide=True)})
        row = replay(level, domain, adapter, read_actions(binary, len(actions)))
        replays.append(row)
        print(f"{game_id}: {level['id']} passed in {len(actions)} inputs, {result['expanded_nodes']} expanded nodes.",
              flush=True)
    write_json(root / "stage5/check_result.json",
               {"status": "passed", "map_schema": "pipeline-new/map-protocol/v1",
                "first_map_sha256": file_hash(original_path), "new_maps": 2, "progressive_levels": 3})
    write_json(root / "stage5/course.json", course)
    write_json(root / "stage6/search_results.json", {"status": "passed", "levels": searches})
    write_json(root / "stage7/replay_results.json", {"status": "passed", "model_api_requests": 0, "levels": replays})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=VERSION)
    verify(parser.parse_args().game)
