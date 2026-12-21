"""Author the click levels and independently plan one witness for each."""
import os
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.models import RuleCases
from pipeline_new.rule_verification import path_rule_evidence, verification_plan
from pipeline_new.runtime import load_game
from pipeline_new.validation import specifications

WORK = Path(os.environ["WORK_ROOT"])
CONTEXT = PIPELINE_CONTEXT
COURSE = read_json(Path(CONTEXT["inputs"]["4"]) / "curriculum.json")
REQUIRED = {stage["id"]: stage["new_rules"] + stage["review_rules"] for stage in COURSE["stages"]}
entries = []
witnesses = {}


def group(handles, key="kite", paint=None):
    return {"key": key, "handles": handles, "paintable": paint is not None,
            "paint": [0, 0, 0] if paint is None else paint}


def keyed(cell, key="kite"):
    return {"cell": cell, "key": key}


def palette(cell, colors):
    return {"cell": cell, "colors": colors}


def pigment(cell, slots):
    return {"cell": cell, "slots": slots}


def add(stage, variant, groups, docks, witness, *, colors=(), hazards=(), walls=(), limit=12):
    identifier = f"{stage}-{variant.lower()}"
    board = {"id": identifier, "groups": groups, "docks": docks, "pigment": list(colors),
             "hazards": list(hazards), "walls": list(walls), "action_limit": limit, "strike_limit": 5}
    entries.append({"variant": variant, "stage_id": stage, "required_rules": REQUIRED[stage], "map": board})
    witnesses[identifier] = witness


stage = "move-the-mean"
add(stage, "A", [group([[0, 0], [2, 0]])], [keyed([1, 1])], [(0, 2)])
add(stage, "B", [group([[0, 0], [2, 0]])], [keyed([0, 2])], [(2, 0), (0, 4)], walls=[[4, 4]])
add(stage, "C", [group([[0, 0], [1, 0], [2, 0]])], [keyed([2, 1])], [(3, 4)], walls=[[3, 3], [4, 3]])

stage = "match-the-palette"
add(stage, "A", [group([[0, 0], [0, 2]], paint=[0, 0, 0])], [palette([2, 2], [9, 12])], [(2, 0), (4, 2)],
    walls=[[3, 3]], colors=[pigment([1, 1], [9, 0, 0]), pigment([2, 2], [0, 12, 0])])
add(stage, "B", [group([[0, 1], [2, 1]], paint=[14, 12, 0])], [palette([2, 2], [8, 12])], [(0, 3), (2, 3)],
    colors=[pigment([1, 2], [8, 0, 0])])
add(stage, "C", [group([[0, 1], [1, 3]], paint=[0, 0, 0])], [palette([2, 3], [6])], [(2, 1), (3, 3)],
    colors=[pigment([1, 2], [6, 0, 6])], walls=[[4, 1], [4, 2]])

stage = "recoil-with-paint"
add(stage, "A", [group([[0, 0], [0, 2]], paint=[0, 0, 0])], [palette([2, 1], [9])], [(2, 0), (4, 0)],
    hazards=[[1, 1]], walls=[[4, 3]], colors=[pigment([1, 1], [9, 0, 0])])
add(stage, "B", [group([[0, 1], [2, 1]], paint=[0, 0, 0])], [palette([0, 2], [8, 12])], [(0, 3), (2, 1), (0, 3)],
    hazards=[[1, 2]], colors=[pigment([1, 2], [8, 0, 12])])
add(stage, "C", [group([[2, 0], [2, 2]], paint=[0, 0, 0])], [palette([1, 1], [14])], [(2, 3), (0, 0)],
    hazards=[[2, 2]], colors=[pigment([2, 2], [0, 14, 0])], walls=[[4, 4], [0, 4]])

stage = "coordinate-groups"
add(stage, "A", [group([[0, 0], [0, 2]], paint=[0, 0, 0]), group([[2, 4], [4, 4]], "beam")],
    [palette([2, 1], [10]), keyed([3, 3], "beam")], [(2, 0), (4, 0), (2, 4), (2, 2)],
    hazards=[[1, 1]], colors=[pigment([1, 1], [0, 10, 0])])
add(stage, "B", [group([[0, 1], [2, 1]], paint=[0, 0, 0]), group([[3, 4], [4, 2]], "beam")],
    [palette([0, 2], [14, 12]), keyed([3, 2], "beam")], [(0, 3), (2, 1), (0, 3), (3, 4), (3, 2)],
    hazards=[[1, 2]], walls=[[1, 4]], colors=[pigment([1, 2], [14, 12, 0])])
add(stage, "C", [group([[2, 0], [2, 2]], paint=[0, 0, 0]), group([[4, 0], [4, 3], [3, 3]], "prism")],
    [palette([1, 1], [6]), keyed([3, 1], "prism")], [(2, 3), (0, 0), (4, 3), (4, 1)],
    hazards=[[2, 2]], walls=[[0, 4], [1, 4]], colors=[pigment([2, 2], [6, 0, 0])])

write_json(WORK / "campaigns.json", {"schema_version": "pipeline-new/campaigns/v1", "game_id": "r11l",
                                      "seed": 0, "levels": entries})
_, _, _, rules = specifications(CONTEXT)
rule_cases = Path(CONTEXT["inputs"]["2"]) / "rule_cases.json"
plan = verification_plan(RuleCases.model_validate(read_json(rule_cases)), rules)
game = load_game(CONTEXT)
results = []
for entry in entries:
    board = entry["map"]
    identifier = board["id"]
    actions = [encode_click(8 + 12 * x, 8 + 12 * y) for x, y in witnesses[identifier]]
    state = game.initial_game(board, 0)
    resources = [{"actions_left": state.actions_left, "strikes": state.strikes}]
    for action in actions:
        state = transition_outcome(game, state, action).state
        assert state.actions_left > 0 and state.strikes < state.strike_limit
        resources.append({"actions_left": state.actions_left, "strikes": state.strikes})
    evidence = path_rule_evidence(game, board, actions, plan)
    assert evidence["won"] and set(entry["required_rules"]) <= set(evidence["covered_rules"]), (identifier, evidence)
    reference = f"witness_paths/{identifier}.bin"
    write_actions(WORK / reference, actions, wide=True)
    results.append({"level_id": identifier, "actions_file": reference, "action_count": len(actions),
                    "resources": resources, **evidence})
write_json(WORK / "authored_witnesses.json", {"status": "passed", "results": results})

