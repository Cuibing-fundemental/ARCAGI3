"""Create the shared map schema, private source probe and independent rule cases."""
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json


STAGE2 = Path(__file__).parent


def integer(minimum, maximum):
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def array(items, min_items, max_items):
    return {"type": "array", "items": items, "minItems": min_items, "maxItems": max_items}


def record(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def write_protocol(rule_ids):
    piece = record(position=array(integer(0, 31), 2, 2), turns=integer(0, 3),
                   pixels=array(array(integer(-1, 15), 1, 20), 1, 20))
    schema = record(
        id={"type": "string", "minLength": 1},
        width=integer(3, 32), height=integer(3, 32), background=integer(0, 15),
        masked={"type": "boolean"}, budget=integer(2, 256),
        selected={"anyOf": [integer(0, 9), {"type": "null"}]},
        pieces=array(piece, 2, 8),
    )
    write_json(STAGE2 / "map_protocol.json", {
        "schema_version": "pipeline-new/map-protocol/v1", "game_id": "cn04",
        "description": "A grid of movable contours. Their palette indices carry port identities.",
        "map_schema": schema, "variant_fields": ["/pieces", "/width", "/height", "/masked"],
        "rule_bindings": {name: dict(description=f"Standard {name} operation on socket boards.", exposure_schema={})
                          for name in rule_ids},
    })


def convert_reference(probe):
    visible = [sprite for sprite in probe["instances"] if sprite["visible"]]
    width, height = probe["grid_size"]
    art = read_json(STAGE2.parent / "stage1" / "visual_assets.json")["assets"]
    return dict(id="visual-fixture-cn04", width=width, height=height,
                background=probe["camera"]["background"], masked=bool(probe["parameters"].get("GreyMasking")),
                budget=probe["parameters"]["MaxSteps"],
                pieces=[dict(position=[item["x"], item["y"]], turns=item["rotation"] // 90,
                             pixels=art[item["name"]]["pixels"]) for item in visible],
                selected=min(range(len(visible)), key=lambda i: visible[i]["x"] ** 2 + visible[i]["y"] ** 2))


def write_examples():
    lesson = dict(id="rule-test-pair", width=8, height=8, background=10, masked=False, budget=10, selected=0,
                  pieces=[dict(position=[3, 3], turns=0, pixels=[[4, 8]]),
                          dict(position=[5, 3], turns=0, pixels=[[8, 14]])])
    write_json(STAGE2 / "example_maps.json",
               {"schema_version": "pipeline-new/example-maps/v1", "game_id": "cn04", "maps": [lesson]})
    cases = []

    def case(name, actions, events, states, rules, *, level=None):
        binary = f"rule_paths/{name}.bin"
        write_actions(STAGE2 / binary, actions, wide=True)
        fixture = {"level": level} if level is not None else {"map_id": lesson["id"]}
        checks = [dict(state=state, status=state.get("status", "running"), triggered_rules=triggers)
                  for state, triggers in zip(states, [[], *events], strict=True)]
        cases.append(dict(id=name, description=name.replace("-", " ").capitalize(), kind="trigger",
                          actions_file=binary, action_count=len(actions), expectations=checks, rule_ids=rules,
                          **fixture))

    case("translate-and-match", [4], [["translation", "pairing"]],
         [{"pieces": [[3, 3, 0], [5, 3, 0]]}, {"pieces": [[4, 3, 0], [5, 3, 0]], "status": "won"}],
         ["translation", "pairing"])
    case("select-second-piece", [encode_click(42, 25)], [["selection"]],
         [{"selected": 0}, {"selected": 1}], ["selection"])
    case("rotate-clockwise", [5], [["rotation"]],
         [{"pieces": [[3, 3, 0], [5, 3, 0]]}, {"pieces": [[3, 3, 1], [5, 3, 0]]}], ["rotation"])
    case("exhaust-two-action-budget", [1, 1], [["translation"], ["step_budget"]],
         [{"spent": 0}, {"spent": 1}, {"spent": 2, "status": "lost"}], ["step_budget"],
         level={**lesson, "id": "rule-test-short", "budget": 2})
    write_json(STAGE2 / "rule_cases.json",
               {"schema_version": "pipeline-new/rule-cases/v1", "cases": cases})
