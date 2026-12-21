"""Author distinct rail layouts and verify manually planned action witnesses."""
import os
from pathlib import Path

from pipeline_new.actions import write_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.models import RuleCases
from pipeline_new.rule_verification import path_rule_evidence, verification_plan
from pipeline_new.runtime import load_game
from pipeline_new.validation import specifications

WORK = Path(os.environ["WORK_ROOT"])
CONTEXT = PIPELINE_CONTEXT
course = read_json(Path(CONTEXT["inputs"]["4"]) / "curriculum.json")
required = {stage["id"]: stage["new_rules"] + stage["review_rules"] for stage in course["stages"]}
entries = []
witnesses = {}


def fixed_group(handles, key="kite", row=0):
    return {"key": key, "row": row, "handles": handles, "paintable": False, "paint": [0, 0, 0]}


def painter(handles, paint=(0, 0, 0)):
    return {"key": "kite", "row": 0, "handles": handles, "paintable": True, "paint": list(paint)}


def keyed(x, key="kite", row=0):
    return {"row": row, "x": x, "key": key}


def palette(x, colors):
    return {"row": 0, "x": x, "colors": colors}


def pigment(x, slots):
    return {"row": 0, "x": x, "slots": slots}


def add(stage, variant, groups, docks, witness, *, width=6, colors=(), hazards=(), walls=(), limit=12):
    identifier = f"{stage}-{variant.lower()}"
    board = {"id": identifier, "width": width, "groups": groups, "docks": docks,
             "pigment": list(colors), "hazards": list(hazards), "walls": list(walls),
             "action_limit": limit, "strike_limit": 5}
    entries.append({"variant": variant, "stage_id": stage, "required_rules": required[stage], "map": board})
    witnesses[identifier] = witness


LEFT, RIGHT, NEXT = 3, 4, 5
stage = "move-the-mean"
add(stage, "A", [fixed_group([0, 2])], [keyed(2)], [RIGHT, RIGHT], width=5)
add(stage, "B", [fixed_group([1, 3])], [keyed(1)], [LEFT], walls=[[0, 4]], width=7)
add(stage, "C", [fixed_group([0, 2, 5])], [keyed(3)], [RIGHT, RIGHT], walls=[[0, 3]], width=7)

stage = "match-the-palette"
add(stage, "A", [painter([0, 2])], [palette(3, [9, 12])], [RIGHT] * 4, width=7,
    colors=[pigment(2, [9, 0, 0]), pigment(3, [0, 12, 0])])
add(stage, "B", [painter([1, 4])], [palette(4, [14, 8])], [RIGHT] * 3,
    colors=[pigment(3, [14, 8, 0])])
add(stage, "C", [painter([1, 3], [13, 0, 0])], [palette(4, [10, 11])], [RIGHT] * 4, width=7,
    colors=[pigment(3, [0, 11, 0]), pigment(4, [10, 0, 0])])

stage = "recoil-with-paint"
add(stage, "A", [painter([2, 1])], [palette(0, [9])], [RIGHT, LEFT, LEFT],
    width=7, hazards=[[0, 2]], walls=[[0, 4]], colors=[pigment(2, [9, 0, 0])])
add(stage, "B", [painter([1, 4])], [palette(1, [8, 12])], [RIGHT, NEXT, LEFT, LEFT],
    hazards=[[0, 3]], colors=[pigment(3, [8, 0, 12])])
add(stage, "C", [painter([4, 1])], [palette(3, [14])], [LEFT, LEFT, RIGHT, RIGHT],
    width=7, hazards=[[0, 1]], colors=[pigment(1, [0, 14, 0])])

stage = "coordinate-rails"
add(stage, "A", [painter([2, 1]), fixed_group([1, 2], "beam", 1)], [palette(0, [10]), keyed(2, "beam", 1)],
    [RIGHT, LEFT, LEFT, NEXT, NEXT, RIGHT], hazards=[[0, 2]], colors=[pigment(2, [0, 10, 0])])
add(stage, "B", [painter([1, 4]), fixed_group([1, 3], "beam", 1)], [palette(1, [14, 12]), keyed(1, "beam", 1)],
    [RIGHT, NEXT, LEFT, LEFT, NEXT, LEFT], hazards=[[0, 3]], colors=[pigment(3, [14, 12, 0])])
add(stage, "C", [painter([3, 2]), fixed_group([2, 3, 3], "prism", 2)], [palette(1, [6]), keyed(3, "prism", 2)],
    [RIGHT, LEFT, LEFT, NEXT, NEXT, RIGHT], width=7, hazards=[[0, 3]], walls=[[2, 4]], colors=[pigment(3, [6, 0, 0])])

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
    actions = witnesses[identifier]
    state = game.initial_game(board, 0)
    resources = [{"actions_left": state.actions_left, "strikes": state.strikes}]
    for action in actions:
        state = transition_outcome(game, state, action).state
        assert state.actions_left > 0 and state.strikes < state.strike_limit
        resources.append({"actions_left": state.actions_left, "strikes": state.strikes})
    evidence = path_rule_evidence(game, board, actions, plan)
    assert evidence["won"] and set(entry["required_rules"]) <= set(evidence["covered_rules"]), (identifier, evidence)
    reference = f"witness_paths/{identifier}.bin"
    write_actions(WORK / reference, actions)
    results.append({"level_id": identifier, "actions_file": reference, "action_count": len(actions),
                    "resources": resources, **evidence})
write_json(WORK / "authored_witnesses.json", {"status": "passed", "results": results})

