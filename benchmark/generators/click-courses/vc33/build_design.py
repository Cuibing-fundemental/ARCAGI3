"""Write the authored map protocol, independent rule cases and course variants."""
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import write_json

ROOT = Path(__file__).resolve().parent
CORE = ["select_control", "spend_step", "transfer_bounds", "transfer_volume", "match_goals", "exhaust_budget"]
EXTRA = "swap_tokens"


def integer(minimum, maximum):
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def record(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def collection(items, minimum, maximum, *, unique=False):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum, "uniqueItems": unique}


def column(length, tokens=(), anchor=8, empty=6, loaded=5):
    return dict(anchor=anchor, length=length, empty_capacity=empty, loaded_capacity=loaded, tokens=list(tokens))


def transfer(first, second):
    return dict(kind="transfer", first=first, second=second)


def bridge(first, second, depth):
    return dict(kind="bridge", first=first, second=second, depth=depth)


def target(color, depth, *lanes):
    return dict(color=color, depth=depth, lanes=list(lanes))


def room(room_id, columns, controls, targets, limit=6):
    return dict(id=room_id, columns=columns, controls=controls, targets=targets, move_limit=limit)


def click_path(level, selectors):
    """Derive concrete screen clicks from the documented layout, independently of game.py."""
    clicks = []
    for selector in selectors:
        if isinstance(selector, tuple):
            x, y = selector
        else:
            control = level["controls"][selector - 1]
            if control["kind"] == "transfer":
                slot = sum(row["kind"] == "transfer" for row in level["controls"][:selector - 1])
                x = 7 + (slot % 4) * 16
                y = 51 + (slot // 4) * 7
            else:
                spacing = 44 // (len(level["columns"]) - 1)
                left_lane = min(control["first"], control["second"])
                x = 8 + left_lane * spacing + spacing // 2
                y = 10 + 4 * control["depth"]
        clicks.append(encode_click(x, y))
    return tuple(clicks)


def envelope(name, **fields):
    return dict(schema_version=f"pipeline-new/{name}", game_id="vc33", **fields)


def build_protocol():
    lane = integer(0, 3)
    depth = integer(0, 9)
    palette = {"enum": [11, 14, 15]}
    transfer_schema = record(dict(kind={"const": "transfer"}, first=lane, second=lane))
    bridge_schema = record(dict(kind={"const": "bridge"}, first=lane, second=lane, depth=depth))
    level = record(dict(id={"type": "string", "minLength": 1},
                        columns=collection(record(dict(anchor=integer(2, 9), length=depth, empty_capacity=depth,
                                                       loaded_capacity=depth, tokens=collection(palette, 0, 4))), 2, 4),
                        controls=collection({"oneOf": [transfer_schema, bridge_schema]}, 1, 12, unique=True),
                        targets=collection(record(dict(color=palette, depth=depth, lanes=collection(lane, 1, 4, unique=True))), 1, 8),
                        move_limit=integer(1, 40)))
    bindings = {key: dict(description=description, exposure_schema={}) for key, description in zip(CORE, [
        "All rooms expose controls that respond to real screen clicks.",
        "Every room has an ordinary-action budget.",
        "All authored rooms include at least one bounded transfer.",
        "All authored rooms include at least one directed volume transfer.",
        "All rooms require matching colored tokens to targets.",
        "Every room can run down its finite move budget.",
    ])}
    bindings[EXTRA] = dict(description="A fixed-depth exchange bridge appears among the controls.",
                           exposure_schema={"required": ["controls"], "properties": {"controls": {"contains": bridge_schema}}})
    package = envelope("map-protocol/v1",
                       description="Depth grows downward and one volume unit is one transfer quantum. Columns are evenly spaced from the left edge. The blue transfer buttons in the bottom panel are 14 by 6 pixels. The first begins at (1,49), horizontal spacing is 16 pixels, and a second row starts at y=56. A bridge is the three-pixel-high bar between adjacent lanes at its target depth. Every ACTION6 click uses actual screen coordinates.",
                       map_schema=level, rule_bindings=bindings,
                       variant_fields=["/columns", "/controls", "/targets"], unordered_fields=["/targets"])
    write_json(ROOT / "stage2" / "map_protocol.json", package)


def expectation(lengths, tokens, remaining, events=(), status="running", actions=None):
    result = dict(state=dict(lengths=lengths, tokens=tokens, remaining_moves=remaining),
                  status=status, triggered_rules=list(events))
    if actions is not None:
        result["available_actions"] = actions
    return result


def build_cases():
    basic = room("example-transfer", [column(1, [11]), column(3)], [transfer(1, 0)],
                 [target(11, 6, 0)], 1)
    exchange = room("example-exchange", [column(1, [11]), column(3)], [transfer(1, 0), bridge(0, 1, 6)],
                    [target(11, 6, 1)], 4)
    blocked_supply = room("empty-donor", [column(0), column(4, [11])], [transfer(0, 1)],
                          [target(11, 3, 1)], 1)
    blocked_clearance = room("loaded-clearance", [column(2), column(2, [11], loaded=2)],
                             [transfer(0, 1)], [target(11, 7, 1)], 2)
    empty_clearance = room("empty-clearance", [column(3, [11]), column(2, empty=3, loaded=2)],
                           [transfer(0, 1)], [target(11, 6, 0)], 2)
    double_swap = room("two-sided-exchange", [column(2, [11]), column(3, [14], anchor=9)],
                       [bridge(0, 1, 6), transfer(0, 1)], [target(11, 6, 1), target(14, 6, 0)], 2)
    matching = room("matching-color-and-lane", [column(2, [11]), column(2, [14]), column(2)],
                    [transfer(2, 0), transfer(2, 1)], [target(11, 5, 0), target(14, 5, 1)], 3)
    base = ("select_control", "spend_step")
    move = base + ("transfer_volume",)
    blocked = base + ("transfer_bounds",)
    swap = base + ("swap_tokens",)
    cases = []

    def case(name, description, kind, tested, level, actions, expectations, published=False):
        filename = f"case_paths/{name}.bin"
        write_actions(ROOT / "stage2" / filename, click_path(level, actions), wide=True)
        row = dict(id=name, description=description, kind=kind, rule_ids=tested, seed=0,
                   actions_file=filename, action_count=len(actions), expectations=expectations)
        row["map_id" if published else "level"] = level["id"] if published else level
        cases.append(row)

    case("last-move-win", "A conservation move wins before the exhausted budget can cause defeat.", "interaction",
         ["select_control", "spend_step", "transfer_volume", "match_goals"], basic, [1], [
             expectation([1, 3], [[11], []], 1, actions=[6]),
             expectation([2, 2], [[11], []], 0, move + ("match_goals",), "won", []),
         ], True)
    case("empty-donor-loss", "An empty donor leaves both columns untouched and a final rejection causes loss.", "interaction",
         ["transfer_bounds", "spend_step", "exhaust_budget"], blocked_supply, [1], [
             expectation([0, 4], [[], [11]], 1),
             expectation([0, 4], [[], [11]], 0, blocked + ("exhaust_budget",), "lost", []),
         ])
    case("loaded-limit", "The receiver's carried token requires clearance above the moving surface.", "boundary",
         ["transfer_bounds"], blocked_clearance, [1], [
             expectation([2, 2], [[], [11]], 2),
             expectation([2, 2], [[], [11]], 1, blocked),
         ])
    case("empty-extra-clearance", "An empty column may extend one unit past the loaded capacity.", "non_trigger",
         ["transfer_bounds"], empty_clearance, [1], [
             expectation([3, 2], [[11], []], 2),
             expectation([2, 3], [[11], []], 1, move + ("match_goals",), "won", []),
         ])
    case("inactive-bridge", "The bridge cannot exchange tokens before both surfaces meet its fixed edge.", "non_trigger",
         ["swap_tokens"], exchange, [2], [
             expectation([1, 3], [[11], []], 4), expectation([1, 3], [[11], []], 3, base),
         ], True)
    case("align-and-exchange", "First conserve volume to align an empty receiver, then exchange the token across the bridge.", "interaction",
         ["swap_tokens", "transfer_volume", "match_goals"], exchange, [1, 2], [
             expectation([1, 3], [[11], []], 4),
             expectation([2, 2], [[11], []], 3, move),
             expectation([2, 2], [[], [11]], 2, swap + ("match_goals",), "won", []),
         ], True)
    case("exchange-two-colors", "Aligned columns with staggered anchors swap both token groups with no volume change.", "trigger",
         ["swap_tokens"], double_swap, [1], [
             expectation([2, 3], [[11], [14]], 2),
             expectation([2, 3], [[14], [11]], 1, swap + ("match_goals",), "won", []),
         ])

    case("background-miss", "A physical click at the corner of the frame misses every control but spends a move.", "non_trigger",
         ["select_control"], exchange, [(63, 63)], [
             expectation([1, 3], [[11], []], 4, actions=[6]),
             expectation([1, 3], [[11], []], 3, ("spend_step",), actions=[6]),
         ], True)
    case("transfer-edge", "The last visible pixel of a transfer button has the same effect as its center.", "trigger",
         ["transfer_volume"], basic, [(14, 54)], [
             expectation([1, 3], [[11], []], 1, actions=[6]),
             expectation([2, 2], [[11], []], 0, move + ("match_goals",), "won", []),
         ], True)
    case("outside-transfer-edge", "The first pixel beyond a transfer button is an empty click.", "non_trigger",
         ["select_control"], exchange, [(15, 54)], [
             expectation([1, 3], [[11], []], 4),
             expectation([1, 3], [[11], []], 3, ("spend_step",)),
         ], True)
    case("all-targets", "A first matching token is insufficient; every token must match its own marker.", "non_trigger",
         ["match_goals"], matching, [1], [
             expectation([2, 2, 2], [[11], [14], []], 3),
             expectation([3, 2, 1], [[11], [14], []], 2, move),
         ])
    verification_text = [
        "Check that the clicked geometry resolves the assigned control, including a miss outside the button.",
        "Assert the counter change for accepted, blocked and unaligned controls.",
        "Exercise an empty donor and compare loaded and empty receivers at the clearance threshold.",
        "Assert before and after lengths and attached token groups to check a conserved quantum.",
        "Check both partial and complete matching, including a last-move win.",
        "Drive a running room to zero remaining moves without matching its goals.",
        "Compare an unaligned bridge, an empty destination and a two-sided exchange.",
    ]
    verification = {key: dict(mode="transition", rationale=text)
                    for key, text in zip(CORE + [EXTRA], verification_text)}
    assumptions = [
        "New layouts normalize gravity to down and one transfer to one integer volume unit.",
        "ACTION6 carries its physical 64x64 coordinates. A click within a visible control half-open rectangle activates that control. A miss or blocked control spends a move. Search includes one representative per rectangle and one for all misses.",
        "A lane's empty and loaded capacities encode wall or floor clearance. A carrier still owns its token group at zero volume, on the anchor edge.",
        "Targets declare the adjacent permitted lanes explicitly. Matching compares logical axial depth and original palette identity.",
        "Exchange is atomic after spending one move. The renderer shows alignment and post-action ownership.",
    ]
    write_json(ROOT / "stage2" / "example_maps.json", envelope("example-maps/v1", maps=[basic, exchange]))
    write_json(ROOT / "stage2" / "rule_cases.json",
               dict(schema_version="pipeline-new/rule-cases/v2", assumptions=assumptions,
                    verification=verification, cases=cases))


STAGES = [
    ("single-direction", ["Carry a token with the moving white surface."],
     [], ["Include a directed transfer and at least one target that needs a height change.", "Include no bridge."],
     "A constrained transfer arrangement makes conservation visible and ties color matching to a specific height."),
    ("balance", ["Use multiple directed transfers to redistribute conserved volume.", "Check all marker matches."],
     [], ["Include at least two transfer controls.", "Include no bridge."],
     "The token carriers change together. Backward and intermediate controls require planning beyond a single repetition."),
    ("exchange", ["Align both white surfaces at the bridge depth, then route colored tokens to their permitted lanes."],
     [EXTRA], ["Include a bridge and a target on a lane different from the matching token's start lane.",
               "A winning path must exchange at least one token across an aligned bridge."],
     "A fixed-depth bridge separates volume management from changing color ownership and makes exchange indispensable."),
]


def build_curriculum():
    stages = []
    for name, objectives, new, constraints, rationale in STAGES:
        stages.append(dict(id=name, objectives=objectives, prerequisites=[stages[-1]["id"]] if stages else [],
                           new_rules=new, review_rules=[], available_rules=CORE + new, map_constraints=constraints, rationale=rationale))
    write_json(ROOT / "stage4" / "curriculum.json", envelope("curriculum/v1", stages=stages))


def build_campaign():
    columns = column
    rooms = [
        [
            room("single-a", [columns(1, [11]), columns(4)], [transfer(1, 0)], [target(11, 6, 0)], 4),
            room("single-b", [columns(1, [14]), columns(1), columns(4)], [transfer(2, 1), transfer(1, 0)], [target(14, 5, 0)], 7),
            room("single-c", [columns(1, [11]), columns(4, [14])], [transfer(1, 0)], [target(11, 5, 0), target(14, 6, 1)], 5),
        ],
        [
            room("balance-a", [columns(2, [11]), columns(4), columns(1, [14])],
                 [transfer(1, 0), transfer(1, 2), transfer(0, 1)], [target(11, 5, 0), target(14, 5, 2)], 7),
            room("balance-b", [columns(1, [15]), columns(2, [14], anchor=9), columns(4)],
                 [transfer(1, 0), transfer(2, 1), transfer(0, 1), transfer(1, 2)],
                 [target(15, 5, 0), target(14, 6, 1)], 8),
            room("balance-c", [columns(4, [11]), columns(1), columns(1, [14]), columns(3)],
                 [transfer(0, 1), transfer(1, 2), transfer(3, 2), transfer(2, 1)],
                 [target(11, 6, 0), target(14, 4, 2)], 8),
        ],
        [
            room("exchange-a", [columns(1, [11]), columns(3)], [transfer(1, 0), bridge(0, 1, 6)],
                 [target(11, 6, 1)], 4),
            room("exchange-b", [columns(1, [14]), columns(1), columns(4)],
                 [transfer(2, 0), transfer(2, 1), bridge(0, 1, 6)],
                 [target(14, 5, 1)], 6),
            room("exchange-c", [columns(3, [11]), columns(2, [15], anchor=9), columns(2)],
                 [transfer(0, 1), transfer(1, 0), bridge(0, 1, 6), transfer(2, 0), transfer(2, 1), transfer(0, 2), transfer(1, 2)],
                 [target(11, 7, 1), target(15, 5, 0)], 7),
        ],
    ]
    rows = []
    for stage, variants in zip(STAGES, rooms):
        for variant, level in zip("ABC", variants):
            rows.append(dict(stage_id=stage[0], variant=variant, required_rules=stage[2], map=level))
    write_json(ROOT / "stage5" / "campaigns.json", envelope("campaigns/v1", seed=0, levels=rows))


if __name__ == "__main__":
    build_protocol()
    build_cases()
    build_curriculum()
    build_campaign()

