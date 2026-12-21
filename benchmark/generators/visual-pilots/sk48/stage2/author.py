"""Convert measured visual fixture data into the shared workshop map protocol."""
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
RULES = ("move_budget", "grow", "shrink", "shift", "push", "match", "undo", "select")


def rail(origin, rotation, length, target, template_origin, head="fixture_head"):
    return dict(origin=list(origin), rotation=rotation, length=length, target=list(target), head=head,
                template=dict(origin=list(template_origin), rotation=0))


def board(identifier, bounds, rails, tokens, *, tracks=(), stops=(), limit=12, undo=True, camera=None):
    return dict(id=identifier, limit=limit, rails=rails, tokens=[list(point) for point in tokens],
                tracks=[list(track) for track in tracks], stops=[list(point) for point in stops], bounds=list(bounds),
                undo=undo, art={name: f"fixture_{name}" for name in ("body", "track", "token", "match")},
                camera=camera or dict(x=0, y=0, width=64, height=64, background=5, letter_box=3))


def convert_first():
    layout = read_json(PILOT / "stage1/visual_probe_layout.json")
    instances = layout["instances"]
    heads = [s for s in instances if "epdquznwmq" in s["tags"]]
    live = next(s for s in heads if s["y"] < 53)
    target = next(s for s in heads if s["y"] > 53)
    segments = [s for s in instances if s["name"] == "qtjqovumxf"]
    length = sum(s["y"] == live["y"] for s in segments)
    markers = [s for s in instances if "elmjchdqcn" in s["tags"]]
    sequence = [s["pixels"][1][1] for s in sorted(markers, key=lambda s: s["x"]) if s["y"] > 53]
    bounds = next(s for s in instances if "jtteddgeyl" in s["tags"])
    tracks = [s for s in instances if "irkeobngyh" in s["tags"]]
    token_positions = [(s["x"], s["y"], s["pixels"][1][1]) for s in markers if s["y"] < 53]
    first = rail((live["x"], live["y"]), live["rotation"], length, sequence,
                 (target["x"], target["y"]), "fixture_head")
    return board("qa-first-frame", (bounds["x"], bounds["y"],
                 len(bounds["pixels"][0]) * bounds["scale"], len(bounds["pixels"]) * bounds["scale"]),
                 [first], token_positions, tracks=[(s["x"], s["y"], 2, 8) for s in tracks],
                 limit=196, camera=layout["camera"])


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def vector(*members):
    return dict(type="array", prefixItems=list(members), minItems=len(members), maxItems=len(members))


def array(items, least=0):
    return dict(type="array", items=items, minItems=least)


def contract():
    integer = dict(type="integer", minimum=0, maximum=255)
    coordinate = dict(type="integer", minimum=0, maximum=64)
    color = dict(type="integer", minimum=0, maximum=15)
    text = dict(type="string", minLength=1)
    rotation = {"enum": [0, 90, 180, 270]}
    point = vector(coordinate, coordinate)
    rectangle = vector(coordinate, coordinate, coordinate, coordinate)
    schema = record(id=text, limit=integer, rails=array(record(origin=point, rotation=rotation, length=integer,
                    target=array(color, 1), head=text, template=record(origin=point, rotation=rotation)), 1),
                    tokens=array(vector(coordinate, coordinate, color), 1), tracks=array(rectangle),
                    stops=array(point), bounds=rectangle, undo=dict(type="boolean"),
                    art=record(body=text, track=text, token=text, match=text),
                    camera=record(x=coordinate, y=coordinate, width=coordinate, height=coordinate,
                                  background=color, letter_box=color))
    exposure = dict(
        undo={"required": ["undo"], "properties": {"undo": {"const": True}}},
        select={"required": ["rails"], "properties": {"rails": {"minItems": 2}}},
    )
    write_json(HERE / "map_protocol.json", dict(schema_version="pipeline-new/map-protocol/v1",
                 game_id="sk48", description="Geometry, staged rail heads and ordered target colors.",
                 map_schema=schema, variant_fields=["/rails", "/tokens", "/tracks", "/stops"],
                 rule_bindings={rule: dict(description=f"Coverage of {rule}.", exposure_schema=exposure.get(rule, {}))
                                for rule in RULES}))


def write_cases():
    one = board("workshop-gauge", (15, 12, 18, 30),
                [rail((9, 30), 0, 1, [11], (10, 56))], [(21, 24, 11)],
                tracks=[(11, 26, 2, 8)])
    two = board("selector-gauge", (15, 12, 36, 30),
                [rail((9, 30), 0, 1, [11], (10, 56)), rail((45, 24), 180, 1, [14], (35, 56), "fixture_alt_head")],
                [(21, 24, 11), (33, 24, 14)], tracks=[(11, 26, 2, 8)])
    write_json(HERE / "example_maps.json", dict(schema_version="pipeline-new/example-maps/v1",
                                                game_id="sk48", maps=[one, two]))
    cases = []

    def sample(remaining, length, y=24, token_x=21, events=(), status="running"):
        return dict(state={"rails": [[9, y, 0, length]], "remaining": remaining,
                           "tokens": [[token_x, 24, 11]]}, status=status, triggered_rules=list(events))

    def case(identifier, example, rules, actions, expectations):
        name = f"rule_paths/{identifier}.bin"
        write_actions(HERE / name, actions, wide=True)
        cases.append(dict(id=identifier, description=f"Check {identifier.replace('-', ' ')} with known state changes.",
                          map_id=example, kind="interaction" if len(rules) > 1 else "trigger",
                          rule_ids=rules, actions_file=name, action_count=len(actions),
                          expectations=expectations))

    case("shift-grow-push-and-match", one["id"], ["move_budget", "shift", "grow", "push", "match"], [1, 4, 4, 4], [
        sample(12, 1, y=30),
        sample(11, 1, events=("move_budget", "shift")),
        sample(10, 2, events=("move_budget", "grow")),
        sample(9, 3, token_x=27, events=("move_budget", "grow", "push")),
        sample(8, 4, token_x=27, events=("move_budget", "grow", "match"), status="won"),
    ])
    case("shrink-and-undo", one["id"], ["shrink", "undo"], [4, 3, 7], [
        sample(12, 1, y=30), sample(11, 2, y=30, events=("move_budget", "grow")),
        sample(10, 1, y=30, events=("move_budget", "shrink")),
        sample(10, 2, y=30, events=("undo",)),
    ])
    case("select-by-template", two["id"], ["select"], [encode_click(36, 57)], [
        dict(state={"selected": 0, "remaining": 12}, status="running"),
        dict(state={"selected": 1, "remaining": 12}, status="running", triggered_rules=["select"]),
    ])
    write_json(HERE / "rule_cases.json", dict(schema_version="pipeline-new/rule-cases/v2", cases=cases,
                 verification={name: dict(mode="transition", rationale="Use an authored transition and check its post-state.")
                               for name in RULES}))


def main():
    write_json(HERE / "visual_probe_map.json", convert_first())
    contract()
    write_cases()
