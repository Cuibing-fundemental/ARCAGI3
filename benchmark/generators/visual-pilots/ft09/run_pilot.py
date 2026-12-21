"""Validate FT09 stages, then solve and replay its original course locally."""
import argparse
from pathlib import Path
import shutil

from pipeline_new.actions import WIDE_ACTION_ENCODING, write_actions
from pipeline_new.common import ROOT, file_hash, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications

from author_contract import author
from extract_reference import write_reference


PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/ft09/0d8bbf25"


def context(stage):
    data = dict(stage=stage, game_id="ft09", work=str(PILOT / f"stage{stage}"),
                inputs={str(number): str(PILOT / f"stage{number}") for number in range(1, stage)},
                require_course_visual=True, require_search_actions=True, require_traced_game=True,
                require_visual_assets=True, require_reference_contract=True, reference_preview=False)
    if stage == 1:
        data["source_root"] = str(SOURCE)
    return data


def gate():
    stage1, stage2, stage3 = (PILOT / f"stage{number}" for number in (1, 2, 3))
    write_reference(SOURCE / "ft09.py", stage1)
    write_json(stage1 / "check_result.json", validate(context(1)))
    author(stage1, stage2)
    write_json(stage2 / "check_result.json", validate(context(2)))
    shutil.copyfile(stage1 / "visual_assets.json", stage3 / "visual_assets.json")
    result = validate(context(3))
    write_json(stage3 / "check_result.json", result)
    print(f"Official visual gate passed: {result['differing_pixels']}, {result['region_changed_pixels']} changing pixels.")


def replay(domain, adapter, level, solution):
    from arcengine import ActionInput, GameAction

    engine = checked_game(adapter, domain, [level], 0)
    reset = ActionInput(id=GameAction.RESET)
    initial = engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True))
    frames = [{**initial, "arc_input": {"id": 0, "data": {}}}]
    state = domain.initial_game(level, 0)
    audits, evidence = [], []
    for step, action in enumerate(solution, 1):
        audits.append({"step": step, **audit_search_actions(domain, state)})
        outcome = transition_outcome(domain, state, action)
        state = outcome.state
        evidence.append(list(outcome.events))
        frames.append(checked_action(engine, adapter, domain, state, action))
    if frames[-1]["engine_state"] != "WIN" or engine._score != 1:
        raise ValueError(f"The engine failed to solve {level['id']}")
    if engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True)) != initial:
        raise ValueError(f"Reset diverged for {level['id']}")
    return dict(id=level["id"], frames=frames, action_count=len(solution), reset="passed",
                events=evidence, click_audits=audits)


def solve(levels, lesson):
    maps = specifications(context(2))[2]
    domain, adapter = load_game(context(7)), load_adapter(context(7))
    summaries, replays = [], []
    for level, aim in zip(levels, lesson, strict=True):
        maps.validate(level)
        if issues := domain.validate_level(level):
            raise ValueError(f"{level['id']}: {issues}")
        answer = prefix_bfs(domain, level, max_seconds=90)
        actions = answer.pop("actions")
        if answer["status"] != "candidate" or not actions or not answer["search_actions_complete"]:
            raise ValueError(f"No complete solution for {level['id']}: {answer}")
        if summaries and len(actions) <= summaries[-1]["action_count"]:
            raise ValueError(f"{level['id']} must exceed its preceding level's shortest solution")
        paths = PILOT / "stage6"
        path = paths / f"{level['id']}.bin"
        write_actions(path, actions, wide=True)
        summaries.append({**answer, "level_id": level["id"], "action_count": len(actions),
                          "actions_file": path.name, "action_encoding": WIDE_ACTION_ENCODING,
                          "path_sha256": file_hash(path)})
        actual = replay(domain, adapter, level, actions)
        coverage = {name for action_events in actual["events"] for name in action_events}
        if not set(aim["required_rules"]) <= coverage:
            raise ValueError(f"{level['id']} did not exercise its teaching rules")
        replays.append(actual)
        print(f"{level['id']}: {len(actions)} actions, native WIN and RESET.", flush=True)
    write_json(PILOT / "stage6" / "search_results.json", {"status": "passed", "levels": summaries})
    write_json(PILOT / "stage7" / "replay_results.json", {"status": "passed", "model_api_requests": 0, "levels": replays})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    gate()
    if not args.reference_only:
        from build_course import original_levels

        levels, lesson = original_levels()
        solve(levels, lesson)
        write_json(PILOT / "stage4" / "lesson.json", {"lessons": lesson})
        write_json(PILOT / "stage5" / "course.json", {"title": "Stencil Circuits", "levels": levels})


if __name__ == "__main__":
    main()
