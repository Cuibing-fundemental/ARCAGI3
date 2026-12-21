"""Run all local AR25 visual-pilot checks without model API calls."""
from pathlib import Path
import runpy
import shutil

from pipeline_new.actions import action_kind, encoding_for, write_actions
from pipeline_new.common import ROOT, file_hash, read_json, write_json
from pipeline_new.game_base import checked_search_actions, encode_click, transition_outcome
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs

HERE = Path(__file__).resolve().parent


def context(stage):
    path = HERE / f"stage{stage}"
    path.mkdir(exist_ok=True)
    ctx = {"stage": stage, "game_id": "ar25", "work": str(path),
           "inputs": {str(n): str(HERE / f"stage{n}") for n in range(1, stage)},
           "require_traced_game": True, "require_search_actions": True,
           "require_visual_assets": True, "require_course_visual": True, "reference_preview": False}
    if stage == 1:
        ctx["source_root"] = str(ROOT.parent / "Kaggle-Starter" / "environment_files" /
                                 "official" / "ar25" / "0c556536")
    return ctx


def audit_clicks(domain, state):
    representatives = {transition_outcome(domain, state, action)
                       for action in checked_search_actions(domain, state) if action_kind(action) == 6}
    real = {transition_outcome(domain, state, encode_click(x, y)) for y in range(64) for x in range(64)}
    if real != representatives:
        raise ValueError("The authored board's representatives omit a concrete click effect.")
    return {"pixels_checked": 4096, "distinct_click_effects": len(real)}


def verify_pilot():
    for stage in range(1, 8):
        (HERE / f"stage{stage}").mkdir(exist_ok=True)
    runpy.run_path(str(HERE / "stage1" / "extract_assets.py"))
    shutil.copyfile(HERE / "stage1/visual_assets.json", HERE / "stage3/visual_assets.json")
    for stage in (1, 2, 3):
        if stage == 2:
            runpy.run_path(str(HERE / "stage2" / "convert_probe.py"))
        checked = validate(context(stage))
        write_json(HERE / f"stage{stage}" / "check_result.json", checked)
        print(f"Stage {stage} checks passed.", flush=True)
    runpy.run_path(str(HERE / "stage5" / "build_level.py"))
    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    design = read_json(HERE / "stage4" / "design.json")
    level = read_json(HERE / "stage5" / "level.json")
    from jsonschema import validate as validate_schema
    validate_schema(level, read_json(HERE / "stage2" / "map_protocol.json")["map_schema"])
    if level["id"] != design["level_id"] or domain.validate_level(level):
        raise ValueError("Invalid original pilot board.")
    state = domain.initial_game(level, 0)
    initial_audit = audit_clicks(domain, state)
    result = prefix_bfs(domain, level, max_expansions=120000, max_seconds=60.0)
    actions = result.pop("actions")
    if result["status"] != "candidate" or 6 not in tuple(map(action_kind, actions)):
        raise ValueError(f"The BFS must solve the original pilot with a real click: {result}")
    search_path = HERE / "stage6" / "path.bin"
    write_actions(search_path, actions, wide=True)
    write_json(HERE / "stage6" / "search_result.json",
               {**result, "level_id": level["id"], "action_count": len(actions), "actions_file": "path.bin",
                "action_encoding": encoding_for(actions, wide=True), "path_sha256": file_hash(search_path)})
    from arcengine import ActionInput, GameAction

    engine = checked_game(adapter, domain, [level], 0)
    steps = [engine_view(engine, adapter, domain)]
    covered = set()
    click_audits = [initial_audit]
    for action in actions:
        transition = transition_outcome(domain, state, action)
        covered.update(transition.events)
        state = transition.state
        steps.append(checked_action(engine, adapter, domain, state, action))
        if action_kind(action) == 6 and not domain.is_terminal(state):
            click_audits.append(audit_clicks(domain, state))
    if not {"translate", "select_object", "slide_axis", "cover_goals"} <= covered:
        raise ValueError("The solution must move both controls and solve the mirror puzzle.")
    if engine._state.value != "WIN" or engine._score != 1 or not domain.is_goal(state):
        raise ValueError("Native ARC replay failed to win the original pilot board.")
    engine.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    if engine.snapshot() != domain.serialize_state(domain.initial_game(level, 0)) or engine._score:
        raise ValueError("Native reset failed to restore the original board.")
    write_json(HERE / "stage7" / "replay_result.json", {
        "status": "passed", "level_id": level["id"], "level_count": 1, "engine_state": "WIN",
        "action_count": len(actions), "covered_rules": sorted(covered), "click_audits": click_audits,
        "reset": "passed", "model_api_requests": 0, "frames": steps,
    })
    print(f"Pilot search and engine replay passed in {len(actions)} actions.", flush=True)


if __name__ == "__main__":
    verify_pilot()
