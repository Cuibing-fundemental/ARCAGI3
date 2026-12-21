"""Replay independently authored action sequences before the fixed search probe."""
from collections import deque
from pathlib import Path

from pipeline_new.actions import write_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.game_base import (action_available, action_kind, checked_search_actions,
                                    encode_click, transition_outcome)
from pipeline_new.models import RuleCases
from pipeline_new.rule_verification import path_rule_evidence, verification_plan
from pipeline_new.runtime import load_game
from pipeline_new.validation import specifications

DESIGN_PATHS = {
    "socket-a": (4, 4), "socket-b": (1, 3), "socket-c": (4, 4, 2, 2),
    "projection-a": (4,), "projection-b": (1,), "projection-c": (4,),
    "axis-control-a": (encode_click(26, 16), 4), "axis-control-b": (encode_click(14, 28), 2),
    "axis-control-c": (encode_click(38, 16), 3),
    "restricted-orbit-a": (4,), "restricted-orbit-b": (2,), "restricted-orbit-c": (4, 2),
    "turn-and-recover-a": (encode_click(32, 16), 4, 7, 1),
    "turn-and-recover-b": (encode_click(14, 34), 2, 7, 3),
    "turn-and-recover-c": (encode_click(32, 16), 4, 7, 1),
}

def wins_without(model, level, seed, excluded_kind):
    initial = model.initial_game(level, seed)
    pending = deque([initial])
    visited = {model.fingerprint(initial)}
    while pending:
        state = pending.popleft()
        if model.is_goal(state):
            return True
        for action in checked_search_actions(model, state):
            if action_kind(action) == excluded_kind:
                continue
            child = model.transition(state, action)
            key = model.fingerprint(child)
            if key not in visited:
                visited.add(key)
                pending.append(child)
    return False


def click_coverage(model, state):
    representatives = {
        transition_outcome(model, state, action)
        for action in checked_search_actions(model, state) if action_kind(action) == 6
    }
    outcomes = {
        transition_outcome(model, state, encode_click(x, y))
        for y in range(64) for x in range(64)
    }
    if representatives != outcomes:
        raise ValueError("Representative clicks do not cover the screen's successor and event outcomes.")
    return {"screen_pixels": 4096, "distinct_outcomes": len(outcomes)}


def check_design_paths(ctx):
    model = load_game(ctx)
    rules = specifications(ctx)[3]
    package = RuleCases.model_validate(read_json(Path(ctx["inputs"]["2"]) / "rule_cases.json"))
    plan = verification_plan(package, rules)
    work = Path(ctx["work"])
    course = read_json(work / "campaigns.json")
    if set(DESIGN_PATHS) != {entry["map"]["id"] for entry in course["levels"]}:
        raise ValueError("Authored paths must cover the current course maps exactly.")
    results = []
    for entry in course["levels"]:
        level = entry["map"]
        action_ids = DESIGN_PATHS[level["id"]]
        state = model.initial_game(level, course["seed"])
        allowances = [state.allowance]
        click_samples = [click_coverage(model, state)]
        for index, action in enumerate(action_ids):
            if not action_available(model, state, action):
                raise ValueError(f"Unavailable action in {level['id']}.")
            outcome = transition_outcome(model, state, action)
            charge = int("action_budget" in outcome.events)
            if outcome.state.allowance != state.allowance - charge:
                raise ValueError(f"Unexpected action charge in {level['id']}.")
            state = outcome.state
            allowances.append(state.allowance)
            if index == 0 and not model.is_terminal(state):
                click_samples.append(click_coverage(model, state))
        evidence = path_rule_evidence(model, level, action_ids, plan, course["seed"])
        if not evidence["won"] or not set(entry["required_rules"]) <= set(evidence["covered_rules"]):
            raise ValueError(f"Design path does not win with rule coverage: {level['id']}.")
        undo_required = "undo_motion" in entry["required_rules"]
        click_required = "select_object" in entry["required_rules"]
        for required, kind in ((click_required, 6), (undo_required, 7)):
            if required and wins_without(model, level, course["seed"], kind):
                raise ValueError(f"A winning path bypasses action kind {kind} in {level['id']}.")
        path = f"design_paths/{level['id']}.bin"
        write_actions(work / path, action_ids, wide=True)
        results.append({"level_id": level["id"], "actions_file": path, "action_count": len(action_ids),
                        "remaining_allowance": allowances, "screen_click_coverage_samples": click_samples,
                        "click_required_in_all_wins": True if click_required else None,
                        "undo_required_in_all_wins": True if undo_required else None,
                        **evidence})
    write_json(work / "design_witnesses.json", {"scope": "authored_domain_replay", "levels": results})