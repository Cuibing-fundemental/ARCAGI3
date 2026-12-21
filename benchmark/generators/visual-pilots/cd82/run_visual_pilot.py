"""Run the CD82 v6 calibration and original level validation with no model calls."""
from pathlib import Path
import runpy
import shutil

from pipeline_new.actions import action_kind, encoding_for, read_actions, write_actions
from pipeline_new.common import ROOT, file_hash, read_json, write_json
from pipeline_new.game_base import encode_click, transition_outcome
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate, audit_search_actions
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications


HERE = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/cd82/fb555c5d"


def context(stage):
    work = HERE / f"stage{stage}"
    work.mkdir(exist_ok=True)
    ctx = {
        "stage": stage, "game_id": "cd82", "work": str(work),
        "inputs": {str(upstream): str(HERE / f"stage{upstream}") for upstream in range(1, stage)},
        "require_traced_game": True, "require_search_actions": True,
        "require_visual_assets": True, "require_course_visual": True, "reference_preview": False,
    }
    if stage == 1:
        ctx["source_root"] = str(SOURCE)
    return ctx


def run_script(path):
    runpy.run_path(str(HERE / path), run_name="__main__")


def calibrate():
    run_script("stage1/extract_source.py")
    for stage in (1, 2, 3):
        validation_context = context(stage)
        if stage == 2:
            run_script("stage2/convert_probe.py")
        elif stage == 3:
            shutil.copyfile(HERE / "stage1/visual_assets.json", HERE / "stage3/visual_assets.json")
        result = validate(validation_context)
        write_json(HERE / f"stage{stage}/check_result.json", result)
        print(f"Stage {stage} checks passed.", flush=True)


def verify_original():
    for stage in (4, 5, 6, 7):
        context(stage)
    run_script("stage5/build_level.py")

    from arcengine import ActionInput, GameAction

    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    level = read_json(HERE / "stage5" / "level.json")
    _, _, maps, _ = specifications(ctx)
    maps.validate(level)
    errors = domain.validate_level(level)
    if errors or maps.exposed_rules(level) != set(domain.exposed_rules(level)):
        raise ValueError(f"Invalid original board: {errors}")
    initial = domain.initial_game(level, 0)
    if domain.is_terminal(initial):
        raise ValueError("The new board must start unsolved.")
    original_goal = read_json(HERE / "stage2" / "visual_probe_map.json")["target"]
    if level["target"] == original_goal:
        raise ValueError("The new target must differ from the official calibration target.")

    result = prefix_bfs(domain, level, max_expansions=120000, max_seconds=60)
    actions = result.pop("actions")
    if result["status"] != "candidate":
        raise ValueError(f"Pilot search failed: {result}")
    if not any(action_kind(action) == 6 for action in actions):
        raise ValueError("The solution must perform a native click.")
    solution = HERE / "stage6" / "solution.bin"
    write_actions(solution, actions, wide=True)
    write_json(HERE / "stage6" / "search_results.json", {
        **result, "level_id": level["id"], "actions_file": solution.name, "action_count": len(actions),
        "action_encoding": encoding_for(actions, wide=True), "path_sha256": file_hash(solution),
    })

    game = checked_game(adapter, domain, [level], 0)
    before = engine_view(game, adapter, domain)
    steps = [{**before, "arc_input": {"id": 0, "data": {}}}]
    seen_rules = set()
    click_audits = [{"after": 0, **audit_search_actions(domain, initial)}]
    state = initial
    for index, action in enumerate(read_actions(solution, len(actions)), 1):
        transition = transition_outcome(domain, state, action)
        seen_rules.update(transition.events)
        state = transition.state
        steps.append(checked_action(game, adapter, domain, state, action))
        if action_kind(action) == 6 and not domain.is_terminal(state):
            click_audits.append({"after": index, **audit_search_actions(domain, state)})
    required = {"move_station", "select_ink", "stamp_panel", "fine_stencil", "match_pattern"}
    if game._state.value != "WIN" or game._score != 1 or not required <= seen_rules:
        raise ValueError(f"Native pilot replay was not won with all mechanisms: {seen_rules}")
    reset_input = ActionInput(id=GameAction.RESET)
    reset_frame = game.perform_action(reset_input, raw=True)
    reset = engine_view(game, adapter, domain, reset_frame)
    if reset["state"] != before["state"] or reset["pixels"] != before["pixels"] or reset["completed"] != 0:
        raise ValueError("Native reset did not restore the starting state and frame.")
    write_json(HERE / "stage7" / "replay_results.json", {
        "status": "passed", "level_count": 1, "level_id": level["id"], "engine_state": "WIN",
        "action_count": len(actions), "covered_rules": sorted(seen_rules), "click_audits": click_audits,
        "reset": "passed", "model_api_requests": 0, "frames": steps,
    })
    print(f"Pilot search and native engine replay passed in {len(actions)} actions.", flush=True)


if __name__ == "__main__":
    import sys
    calibrate()
    if "--calibration-only" not in sys.argv:
        verify_original()
