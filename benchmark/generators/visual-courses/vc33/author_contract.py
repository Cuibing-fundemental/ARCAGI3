"""Bind native source roles to the same map protocol used by original courses."""
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json


ROOT = Path(__file__).resolve().parent
STAGE2 = ROOT / "stage2"
CORE = ("select_control", "spend_step", "transfer_bounds", "transfer_volume", "match_goals", "exhaust_budget")
EXTRA = "swap_tokens"
PALETTE_NAMES = {11: "yellow", 14: "green", 15: "violet"}
ROLES = {"0004sttgkofqwb": "bridge", "0010gnulkywfpz": "target", "0016uciqlhjlom": "token",
         "0022jvmlspyigc": "transfer", "0025yfyiswdvoh": "wall", "0043nzrtobajqi": "column"}


def width_height(sprite):
    width, height = len(sprite["pixels"][0]), len(sprite["pixels"])
    return (height, width) if sprite["rotation"] % 180 else (width, height)


def art(asset, width, height, rotation=0, layer=1):
    return dict(asset=asset, width=width, height=height, rotation=rotation, layer=layer)


def wall(x, y, width, height, layer=0):
    return dict(x=x, y=y, width=width, height=height, layer=layer)


def column(lane, width, anchor, length, capacity, layer=0, loaded_capacity=None):
    return dict(lane=lane, width=width, anchor=anchor, length=length, capacity=capacity, layer=layer,
                loaded_capacity=capacity if loaded_capacity is None else loaded_capacity)


def token(color, carrier, offset, rotation=0, layer=1):
    return dict(color=color, carrier=carrier, offset=offset,
                art=art(f"token_{PALETTE_NAMES[color]}", 3, 3, rotation, layer))


def target(color, x, y, carriers, rotation=0, layer=1):
    width, height = (3, 2) if rotation % 180 else (2, 3)
    return dict(color=color, x=x, y=y, carriers=carriers,
                art=art(f"target_{PALETTE_NAMES[color]}", width, height, rotation, layer))


def transfer(x, y, donor, receiver, rotation=0, layer=1):
    return dict(x=x, y=y, kind="transfer", first=donor, second=receiver,
                art=art("transfer_small", 2, 2, rotation, layer))


def bridge(x, y, first, second, rotation=0, layer=3):
    width, height = (8, 2) if rotation % 180 else (2, 8)
    return dict(x=x, y=y, kind="bridge", first=first, second=second,
                art=art("bridge_small", width, height, rotation, layer))


def board(identifier, gravity, camera, columns, tokens, targets, controls, walls, limit):
    return dict(id=identifier, gravity=gravity, camera=camera, columns=columns, tokens=tokens,
                targets=targets, controls=controls, walls=walls, move_limit=limit)


def convert_reference():
    layout = read_json(ROOT / "stage1" / "visual_probe_layout.json")
    roles = {role: [] for role in ROLES.values()}
    for sprite in layout["instances"]:
        role = next((ROLES[tag] for tag in sprite["tags"] if tag in ROLES), None)
        if role is None:
            raise ValueError("Unexpected role in the first native layout")
        roles[role].append(sprite)
    gravity = layout["parameters"]["Gravity"]
    axis = 0 if gravity[0] else 1
    sign = 1 if gravity[axis] > 0 else -1
    cross_axis = 1 - axis
    aligned = lambda sprite: ((sprite["x"], sprite["y"])[axis], (sprite["x"], sprite["y"])[cross_axis])
    columns, walls, targets, tokens, controls = [], [], [], [], []
    for sprite in roles["wall"]:
        width, height = width_height(sprite)
        if {pixel for row in sprite["pixels"] for pixel in row} != {5}:
            raise ValueError("Expected a solid divider in the first native board")
        walls.append(wall(sprite["x"], sprite["y"], width, height, sprite["layer"]))
    for sprite in sorted(roles["column"], key=lambda item: aligned(item)[1]):
        position, lane = aligned(sprite)
        dims = width_height(sprite)
        length, width = dims[axis], dims[cross_axis]
        anchor = position + length if sign > 0 else position
        adjacent = [wall for wall in walls if (wall["x"], wall["y"])[cross_axis] == lane + width
                    or (wall["x"], wall["y"])[cross_axis] + (wall["width"], wall["height"])[cross_axis] == lane]
        if not adjacent:
            raise ValueError("Every first-board reservoir borders the divider")
        capacity = min(sign * (anchor - (wall["x"], wall["y"])[axis]) for wall in adjacent)
        columns.append(column(lane, width, anchor, length, capacity, sprite["layer"]))
    for sprite in roles["token"]:
        position, cross = aligned(sprite)
        axial_size = width_height(sprite)[axis]
        carrier = next(index for index, col in enumerate(columns)
                       if col["lane"] <= cross < col["lane"] + col["width"]
                       and col["anchor"] - sign * col["length"] == (position + axial_size if sign > 0 else position))
        color = next(pixel for row in sprite["pixels"] for pixel in row if pixel in PALETTE_NAMES)
        tokens.append(token(color, carrier, cross - columns[carrier]["lane"], sprite["rotation"], sprite["layer"]))
    for sprite in roles["target"]:
        _, cross = aligned(sprite)
        supporting_wall = next(wall for wall in walls if
                               (wall["x"], wall["y"])[cross_axis] <= cross <
                               (wall["x"], wall["y"])[cross_axis] + (wall["width"], wall["height"])[cross_axis])
        wall_start = (supporting_wall["x"], supporting_wall["y"])[cross_axis]
        wall_end = wall_start + (supporting_wall["width"], supporting_wall["height"])[cross_axis]
        lanes = [index for index, row in enumerate(columns)
                 if row["lane"] == wall_end or row["lane"] + row["width"] == wall_start]
        color = next(pixel for row in sprite["pixels"] for pixel in row if pixel in PALETTE_NAMES)
        targets.append(target(color, sprite["x"], sprite["y"], lanes, sprite["rotation"], sprite["layer"]))
    for sprite in roles["transfer"]:
        _, cross = aligned(sprite)
        receiver = next(index for index, col in enumerate(columns) if col["lane"] <= cross < col["lane"] + col["width"])
        donor = next(index for index in range(len(columns)) if index != receiver)
        controls.append(transfer(sprite["x"], sprite["y"], donor, receiver, sprite["rotation"], sprite["layer"]))
    if roles["bridge"]:
        raise ValueError("The first native board should have two reservoirs and no bridge")
    return board("first-reservoir-fixture", gravity, layout["camera"], columns, tokens, targets,
                 controls, walls, layout["parameters"]["StepCounter"])


def integer(low, high):
    return dict(type="integer", minimum=low, maximum=high)


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def array(items, low, high, **extra):
    return dict(type="array", items=items, minItems=low, maxItems=high, **extra)


def write_protocol():
    axis, pixels, palette = integer(0, 64), integer(1, 64), {"enum": [11, 14, 15]}
    lane = integer(0, 7)
    x_y = dict(x=axis, y=axis)
    layer = integer(0, 8)
    role_art = record(asset={"enum": [f"{role}_{suffix}" for role, suffixes in
                                      (("token", PALETTE_NAMES.values()), ("target", PALETTE_NAMES.values()),
                                       ("transfer", ("small", "large")), ("bridge", ("small", "large")))
                                      for suffix in suffixes]},
                      width=pixels, height=pixels, rotation={"enum": [0, 90, 180, 270]}, layer=layer)
    schema = record(
        id=dict(type="string", minLength=1), move_limit=integer(1, 200),
        gravity=array(integer(-3, 3), 2, 2),
        camera=record(**x_y, width=pixels, height=pixels, background=integer(0, 15), letter_box=integer(0, 15)),
        columns=array(record(lane=axis, width=pixels, anchor=axis, length=axis, capacity=axis,
                             loaded_capacity=axis, layer=layer), 2, 8),
        tokens=array(record(color=palette, carrier=lane, offset=axis, art=role_art), 1, 8),
        targets=array(record(**x_y, color=palette, carriers=array(lane, 1, 8, uniqueItems=True), art=role_art), 1, 8),
        controls=array(record(**x_y, kind={"enum": ["transfer", "bridge"]}, first=lane, second=lane, art=role_art), 1, 20),
        walls=array(record(**x_y, width=pixels, height=pixels, layer=layer), 1, 16),
    )
    bridge_exposure = {"required": ["controls"], "properties": {"controls": {"contains": {
        "required": ["kind"], "properties": {"kind": {"const": "bridge"}}}}}}
    rules = {rule: dict(description=f"Core rule {rule} on all valid reservoirs.", exposure_schema={})
             for rule in CORE}
    rules[EXTRA] = dict(description="A bridge occupies the gap between two chambers.", exposure_schema=bridge_exposure)
    write_json(STAGE2 / "map_protocol.json", dict(schema_version="pipeline-new/map-protocol/v1", game_id="vc33",
               description="Native reservoir geometry. Columns have anchored axial lengths, tokens ride the upstream surface, and each goal marker is attached to adjacent chambers. Click geometry, visual layers and art refer to the same native view.",
               map_schema=schema, rule_bindings=rules, variant_fields=["/columns", "/tokens", "/targets", "/controls", "/walls"],
               unordered_fields=["/targets", "/walls"]))


def test_board(identifier, *, donor_length=8, limit=5):
    return board(identifier, [0, 2], dict(x=0, y=0, width=32, height=32, background=3, letter_box=4),
                 [column(2, 6, 16, 4, 10), column(10, 6, 16, donor_length, 10)],
                 [token(11, 0, 2)], [target(11, 16, 7, [1])],
                 [transfer(10, 14, 1, 0), bridge(8, 2, 0, 1)],
                 [wall(8, 2, 2, 14), wall(16, 5, 2, 11)], limit)


def write_cases(reference):
    cases = []
    base = ["select_control", "spend_step"]
    moved = base + ["transfer_volume"]

    def add(identifier, description, kind, rules, level, points, expected, example=False):
        binary = f"rule_paths/{identifier}.bin"
        write_actions(STAGE2 / binary, [encode_click(x, y) for x, y in points], wide=True)
        case = dict(id=identifier, description=description, kind=kind, rule_ids=rules, seed=0,
                    actions_file=binary, action_count=len(points), expectations=expected)
        case["map_id" if example else "level"] = level["id"] if example else level
        cases.append(case)

    # Event assertions use only causal fields that can be checked independently.
    def event_expect(lengths, remaining, events=(), status="running", available=None):
        return dict(state=dict(lengths=lengths, remaining=remaining), status=status, triggered_rules=list(events),
                    available_actions=available)

    add("move-to-match", "Three lower transfers move the yellow token to the wall marker.", "interaction",
        ["select_control", "spend_step", "transfer_volume", "match_goals"], reference, [(61, 33)] * 3, [
            event_expect([16, 6], 50, available=[6]),
            event_expect([14, 8], 49, moved),
            event_expect([12, 10], 48, moved),
            event_expect([10, 12], 47, moved + ["match_goals"], "won", []),
        ], True)
    add("free-click-miss", "The transfer's first outside pixel spends a move without selecting it.", "non_trigger",
        ["select_control"], reference, [(59, 33)], [
            event_expect([16, 6], 50),
            event_expect([16, 6], 49, ["spend_step"]),
        ], True)
    add("reverse-transfer", "The upper button changes both columns in the opposite direction.", "trigger",
        ["transfer_volume"], reference, [(60, 24)], [
            event_expect([16, 6], 50),
            event_expect([18, 4], 49, moved),
        ], True)
    exhausted = test_board("empty-supply", donor_length=0, limit=1)
    add("empty-supply-loss", "An empty donor rejects transfer; the last spent move causes loss.", "interaction",
        ["transfer_bounds", "spend_step", "exhaust_budget"], exhausted, [(21, 29)], [
            event_expect([4, 0], 1),
            event_expect([4, 0], 0, base + ["transfer_bounds", "exhaust_budget"], "lost", []),
        ])
    test = test_board("exchange-sample")
    add("unaligned-bridge", "Clicking a bridge before both fronts meet does not exchange tokens.", "non_trigger",
        ["swap_tokens"], test, [(17, 8)], [
            event_expect([4, 8], 5),
            event_expect([4, 8], 4, base),
        ])
    add("align-exchange-win", "After one transfer aligns both surfaces, the bridge moves the color to the matching wall.",
        "interaction", ["swap_tokens", "transfer_volume", "match_goals"], test, [(21, 29), (17, 8)], [
            event_expect([4, 8], 5),
            event_expect([6, 6], 4, moved),
            event_expect([6, 6], 3, base + ["swap_tokens", "match_goals"], "won", []),
        ])
    rationale = {
        "select_control": "Contrast two opposite controls with a miss next to a blue button.",
        "spend_step": "Track the counter after successful, blocked and missed clicks.",
        "transfer_bounds": "An empty donor must reject a transfer while still spending the action.",
        "transfer_volume": "Check the opposing changes in the sampled lengths for each direction.",
        "match_goals": "Verify both axial matching without exchange and matching after changing carriers.",
        "exhaust_budget": "Exercise the final click with no remaining moves or matching token.",
        "swap_tokens": "Compare clicks before and after alignment at the bridge edge.",
    }
    write_json(STAGE2 / "rule_cases.json", dict(
        schema_version="pipeline-new/rule-cases/v2",
        assumptions=["Only the opaque interactive control rectangles respond; the supplied layouts expose each separately.",
                     "A completed transfer conserves axial lengths and keeps tokens on the moving white fronts.",
                     "Bridge motion resolves atomically in the final frame. The bridge highlight may first appear after successful activity.",
                     "A column capacity records the first blocking wall or reserve, including loaded clearance when it differs."],
        verification={rule: dict(mode="transition", rationale=rationale[rule]) for rule in (*CORE, EXTRA)},
        cases=cases,
    ))


def run():
    reference = convert_reference()
    write_json(STAGE2 / "visual_probe_map.json", reference)
    write_json(STAGE2 / "example_maps.json", dict(schema_version="pipeline-new/example-maps/v1",
                                                game_id="vc33", maps=[reference]))
    write_protocol()
    write_cases(reference)


if __name__ == "__main__":
    run()

