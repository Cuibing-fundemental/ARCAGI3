"""Run source parity, course BFS, native replay and exact RESET without model APIs."""
from pathlib import Path
import argparse

from pipeline_new.actions import action_kind, encoding_for, read_actions, write_actions
from pipeline_new.common import ROOT, file_hash, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications

from design_levels import author, GAME_ID, TITLE


HERE = Path(__file__).resolve().parent
ORIGINAL = ROOT / ".local" / "visual-pilots" / GAME_ID


def make_course(context, source_checks, *, skip_reference=False):
    from arcengine import ActionInput, GameAction

    for stage in range(4, 8):
        (HERE / f"stage{stage}").mkdir(exist_ok=True)
    if not skip_reference:
        source_checks()
    visual_proof = read_json(HERE / "stage3" / "check_result.json")
    if visual_proof["status"] != "passed" or visual_proof["differing_pixels"] != [0, 0]:
        raise ValueError("The shared renderer must pass independently captured source frames.")
    ctx = context(7)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, maps, _ = specifications(ctx)
    base_path = ORIGINAL / "stage5" / "level.json"
    base = read_json(base_path)
    levels, notes, required_rules = author(base)
    if len(levels) != 3 or levels[0] != read_json(base_path):
        raise ValueError("The original pilot map must remain the unmodified first level.")
    identifiers = [level["id"] for level in levels]
    if len(set(identifiers)) != 3:
        raise ValueError("Course identities must be distinct.")
    for level in levels:
        maps.validate(level)
        if errors := domain.validate_level(level):
            raise ValueError(f"{level['id']}: {errors}")
        if maps.exposed_rules(level) != set(domain.exposed_rules(level)):
            raise ValueError(f"Protocol and gameplay rule exposure differ: {level['id']}")
        if domain.is_terminal(domain.initial_game(level, 0)):
            raise ValueError(f"The level is already terminal: {level['id']}")

    write_json(HERE / "stage4" / "design.json", {"title": TITLE, "levels": notes})
    write_json(HERE / "stage5" / "course.json", {"game_id": GAME_ID, "title": TITLE, "levels": levels})
    write_json(HERE / "stage5" / "check_result.json",
               {"status": "passed", "unchanged_first_map": True, "original_map_sha256": file_hash(base_path),
                "level_ids": identifiers, "model_api_requests": 0, "scope": "same_v6_map_schema"})

    results = []
    for index, level in enumerate(levels, 1):
        print(f"Searching {level['id']}.", flush=True)
        found = prefix_bfs(domain, level, max_seconds=105, max_expansions=180000)
        actions = found.pop("actions")
        if found["status"] != "candidate" or not any(action_kind(action) == 6 for action in actions):
            raise ValueError(f"{level['id']} has no verified coordinate solution: {found}")
        if results and found["solution_depth"] <= results[-1]["solution_depth"]:
            raise ValueError(f"Shortest paths failed to increase: {results[-1]['solution_depth']} then {found['solution_depth']}")
        path = HERE / "stage6" / f"solution-{index}.bin"
        write_actions(path, actions, wide=True)
        results.append({**found, "id": level["id"], "level_id": level["id"], "action_count": len(actions),
                        "actions_file": path.name, "action_encoding": encoding_for(actions, wide=True),
                        "path_sha256": file_hash(path)})
        write_json(HERE / "stage6" / "search_results.json", {"game_id": GAME_ID, "results": results})
        print(f"{level['id']}: {len(actions)} actions.", flush=True)

    reset_input = ActionInput(id=GameAction.RESET)
    course = checked_game(adapter, domain, levels, 0)
    opening = engine_view(course, adapter, domain, course.perform_action(reset_input, raw=True))
    records = []
    for level, result, required in zip(levels, results, required_rules):
        actions = read_actions(HERE / "stage6" / result["actions_file"], result["action_count"])
        engine = checked_game(adapter, domain, [level], 0)
        first = engine_view(engine, adapter, domain, engine.perform_action(reset_input, raw=True))
        frames = [{**first, "arc_input": {"id": 0, "data": {}}}]
        state = domain.initial_game(level, 0)
        covered = set()
        audits = [{"after": 0, **audit_search_actions(domain, state)}]
        for step, action in enumerate(actions, 1):
            outcome = transition_outcome(domain, state, action)
            covered.update(outcome.events)
            state = outcome.state
            frames.append(checked_action(engine, adapter, domain, state, action))
            checked_action(course, adapter, domain, state, action)
            if len(audits) < 2 and action_kind(action) == 6 and not domain.is_terminal(state):
                audits.append({"after": step, **audit_search_actions(domain, state)})
        if frames[-1]["engine_state"] != "WIN" or engine._score != 1 or required - covered:
            raise ValueError(f"Native replay failed or lacks required mechanics: {level['id']} {required - covered}")
        reset = engine_view(engine, adapter, domain, engine.perform_action(reset_input, raw=True))
        if reset != first:
            raise ValueError(f"Native RESET failed to restore the frame and state on {level['id']}")
        records.append({"id": level["id"], "action_count": len(actions),
                        "click_count": sum(action_kind(action) == 6 for action in actions),
                        "engine_state": "WIN", "reset": "passed", "frames": frames, "covered_rules": sorted(covered),
                        "click_audits": audits, "actions_file": result["actions_file"], "actions_stage": 6})
    if course._state.value != "WIN" or course._score != 3:
        raise ValueError("The continuous three-level campaign failed to reach WIN.")
    if engine_view(course, adapter, domain, course.perform_action(reset_input, raw=True)) != opening:
        raise ValueError("The continuous campaign RESET did not restore the first board.")
    write_json(HERE / "stage7" / "replay_results.json", {
        "status": "passed", "game_id": GAME_ID, "level_count": 3, "levels": records,
        "course_engine_state": "WIN", "course_reset": "passed", "model_api_requests": 0,
    })
    print(f"{TITLE}: course WIN and exact RESET.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    from run_visual_pilot import calibrate as source_checks, context
    make_course(context, source_checks, skip_reference=args.skip_reference)


if __name__ == "__main__":
    main()
