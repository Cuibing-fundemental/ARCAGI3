"""Run local SK48-inspired course authoring, validation, search, and replay."""
import argparse
from pathlib import Path
import shutil

from pipeline_new.actions import read_actions, write_actions
from pipeline_new.common import ROOT, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications
from arcengine import ActionInput, GameAction


HERE = Path(__file__).resolve().parent


def context(stage):
    work = HERE / f"stage{stage}"
    work.mkdir(exist_ok=True)
    ctx = {"stage": stage, "work": str(work), "game_id": "sk48",
           "inputs": {str(i): str(HERE / f"stage{i}") for i in range(1, stage)},
           "require_course_visual": True, "require_visual_assets": True, "require_search_actions": True,
           "require_reference_contract": True, "require_traced_game": True, "reference_preview": False}
    if stage == 1:
        ctx["source_root"] = str(ROOT.parent / "Kaggle-Starter/environment_files/official/sk48/d8078629")
    return ctx


def verify_reference():
    from stage1 import extract
    from stage2 import author

    extract.main()
    for stage in (1, 2, 3):
        ctx = context(stage)
        if stage == 2:
            author.main()
        if stage == 3:
            shutil.copyfile(HERE / "stage1/visual_assets.json", HERE / "stage3/visual_assets.json")
        evidence = validate(ctx)
        write_json(Path(ctx["work"]) / "check_result.json", evidence)
        print(f"Stage {stage} passed.", flush=True)


def verify_course():
    for stage in (4, 5, 6, 7):
        context(stage)
    from stage5 import design

    course = design.course()
    write_json(HERE / "stage5/course.json", course)
    ctx = context(7)
    _, _, maps, _ = specifications(ctx)
    domain, renderer = load_game(ctx), load_adapter(ctx)
    levels, search_rows = [], []
    previous = 0
    for level in course["levels"]:
        maps.validate(level)
        errors = domain.validate_level(level)
        if errors:
            raise ValueError(errors)
        print(f"Searching {level['id']}.", flush=True)
        search = prefix_bfs(domain, level, max_expansions=130000, max_seconds=200)
        actions = search.pop("actions")
        print(f"Search outcome: {search}", flush=True)
        if search["status"] != "candidate" or not search["search_actions_complete"] or len(actions) <= previous:
            raise ValueError(f"Expected a strictly longer certified path: {level['id']} / {search}")
        previous = len(actions)
        binary = f"{level['id']}.bin"
        write_actions(HERE / "stage6" / binary, actions, wide=True)
        search_rows.append(dict(id=level["id"], actions_file=binary, action_count=len(actions), **search))

        engine = checked_game(renderer, domain, [level], 0)
        reset = ActionInput(id=GameAction.RESET)
        frames = [engine_view(engine, renderer, domain, engine.perform_action(reset, raw=True))]
        state = domain.initial_game(level, 0)
        outcome_events = set()
        audits = []
        for action in actions:
            audits.append(audit_search_actions(domain, state))
            outcome = transition_outcome(domain, state, action)
            state = outcome.state
            outcome_events.update(outcome.events)
            frames.append(checked_action(engine, renderer, domain, state, action))
        if frames[-1]["engine_state"] != "WIN":
            raise ValueError(f"Expected native engine win: {level['id']}")
        replay_reset = engine_view(engine, renderer, domain, engine.perform_action(reset, raw=True))
        if frames[0] != replay_reset:
            raise ValueError(f"Native engine reset mismatch: {level['id']}")
        levels.append(dict(id=level["id"], frames=frames, action_count=len(actions), reset="passed",
                           rules_exercised=sorted(outcome_events), click_audits=audits))
        print(f"Verified {level['id']} with {len(actions)} actions.", flush=True)
    write_json(HERE / "stage6/search_results.json", {"levels": search_rows})
    write_json(HERE / "stage7/replay_results.json", {"levels": levels, "model_api_requests": 0})


def verify_progression():
    ctx = context(7)
    domain, renderer = load_game(ctx), load_adapter(ctx)
    course = read_json(HERE / "stage5/course.json")["levels"]
    searches = read_json(HERE / "stage6/search_results.json")["levels"]
    independent_replays = read_json(HERE / "stage7/replay_results.json")["levels"]
    engine = checked_game(renderer, domain, course, 0)
    reset = ActionInput(id=GameAction.RESET)
    initial = engine_view(engine, renderer, domain, engine.perform_action(reset, raw=True))
    for index, (level, search, replay) in enumerate(zip(course, searches, independent_replays, strict=True)):
        state = domain.initial_game(level, 0)
        actions = read_actions(HERE / "stage6" / search["actions_file"], search["action_count"])
        for action, reference in zip(actions, replay["frames"][1:], strict=True):
            state = domain.transition(state, action)
            actual = checked_action(engine, renderer, domain, state, action)
            if actual["pixels"] != reference["pixels"] or engine.level_index != index:
                raise ValueError("Continuous replay differs from the stand-alone level visuals")
    if engine._state.value != "WIN" or engine._score != len(course):
        raise ValueError("Native workshop course did not finish all its levels")
    if initial != engine_view(engine, renderer, domain, engine.perform_action(reset, raw=True)):
        raise ValueError("Native course reset did not restore level one")
    write_json(HERE / "stage7/progression.json",
               {"status": "passed", "levels_completed": len(course), "reset": "passed"})
    print("Continuous native progression and reset passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--progression-only", action="store_true")
    options = parser.parse_args()
    if not options.progression_only:
        verify_reference()
        if not options.reference_only:
            verify_course()
    if not options.reference_only:
        verify_progression()
