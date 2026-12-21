"""Validate the S5I5 visual reference and generate three local original puzzles."""

import argparse
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import (
    audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate,
)
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE

PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/s5i5/18d95033"
ROLE = {
    "0001qwdmnlybkb": "beam",
    "0064ocqkuqacti": "payload",
    "0066ghlkyvdbgg": "resize",
    "0089rvqdprjwpz": "rotate",
    "0087vvmblxkzdi": "goal",
}
RULES = {
    "click_cost": "A native click consumes one action even when it misses a control.",
    "dock_payloads": "Finish when a payload covers every maroon dock coordinate.",
    "resize_set": "The two halves of a length control shorten or extend all matching beams by one tile.",
    "rotate_set": "A turn control rotates all matching beams around their gray caps.",
    "reject_collision": "Reject a click that would make beams overlap and spend its action.",
}
PRESENTATION = "Beam caps, same-color controls, maroon payloads and docks, and the action meter are visible."


def path(stage, name):
    return PILOT / f"stage{stage}" / name


def ctx(stage):
    work = PILOT / f"stage{stage}"
    work.mkdir(exist_ok=True)
    return {
        "stage": stage, "work": str(work), "game_id": "s5i5",
        **({"source_root": str(SOURCE)} if stage == 1 else {}),
        "inputs": {str(i): str(PILOT / f"stage{i}") for i in range(1, stage)},
        "require_course_visual": True, "require_visual_assets": True, "require_search_actions": True,
        "require_traced_game": True, "require_reference_contract": True, "reference_preview": False,
    }


def role(tags):
    return next((ROLE[tag] for tag in tags if tag in ROLE), None)


def capture():
    from arcengine import ActionInput, GameAction

    stage = ctx(1)
    source = load_module(SOURCE / "s5i5.py")
    header = (SOURCE / "s5i5.py").read_text().split("import numpy", 1)[0]
    path(1, "SOURCE_LICENSE.txt").write_text(header)
    write_json(path(1, "visual_probe.json"), {
        "module": "s5i5.py", "factory": "S5i5",
        "action": {"id": 6, "data": {"x": 22, "y": 36}},
        "purpose": "Shorten the yellow beam by one tile and carry its maroon payload up three pixels.",
        "region": [9, 29, 12, 36],
    })
    rules = {**RULES, "readable_geometry": PRESENTATION}
    for kind, names in (
        ("core", ("click_cost", "dock_payloads", "readable_geometry")),
        ("additional", ("resize_set", "rotate_set", "reject_collision")),
    ):
        write_json(path(1, f"{kind}_rules.json"), {
            "schema_version": "pipeline-new/rules/v1", "game_id": "s5i5", "kind": kind,
            "rules": [
                {"id": identifier, "description": rules[identifier], "condition": "The relevant part is on the board.",
                 "state_changes": [rules[identifier]], "execution_order": i,
                 "boundary_cases": ["A click outside a control still consumes one action."], "status": "supported",
                 "scope": "logic" if identifier in RULES else "presentation", "reachable": True}
                for i, identifier in enumerate(names)
            ],
        })
    maps = []
    entity_types = dict.fromkeys(ROLE.values(), {})
    for index, board in enumerate(source.levels, 1):
        identifier = f"official-{index}"
        entities = [
            {"id": f"object-{i}", "type": kind, "position": [part.x, part.y], "rule_ids": [],
             "properties": {"name": part.name, "layer": part.layer, "width": part.width, "height": part.height}}
            for i, part in enumerate(board.get_sprites())
            if (kind := role(part.tags)) and 0 <= part.x < 64 and 0 <= part.y < 64
        ]
        maps.append({"id": identifier, "width": 64, "height": 64, "entities": entities,
                     "initial": {"budget": board.get_data("StepCounter")},
                     "goals": [{"align_all": [e["position"] for e in entities if e["type"] == "goal"]}],
                     "rule_ids": list(RULES)})
    write_json(path(1, "maps.json"), {"schema_version": "pipeline-new/maps/v1", "game_id": "s5i5",
                                     "entity_types": entity_types, "assets": {}, "maps": maps})
    materials = {}
    for part in source.levels[0].get_sprites():
        kind = role(part.tags)
        if kind not in ("resize", "payload", "goal") or part.name in materials:
            continue
        materials[part.name] = {
            "description": f"Source reference {kind}", "roles": [kind],
            "usage": "Native signed palette indices for independently checking material, transparency and layer.",
            "pixels": part.pixels.tolist(), "applicable_maps": ["official-1"], "metadata": {"layer": part.layer},
        }
    package = {"schema_version": "pipeline-new/visual-assets/v1", "game_id": "s5i5", "palette": PALETTE,
               "summary": "Beam control and docking motifs captured for the native visual calibration.",
               "assets": materials,
               "bindings": [{"role": name, "asset_ids": [key for key, asset in materials.items() if name in asset["roles"]],
                             "usage": "Compare the corresponding material and its signed pixels."}
                            for name in ("resize", "payload", "goal")]}
    write_json(path(1, "visual_assets.json"), package)
    result = validate(stage)
    write_json(path(1, "check_result.json"), {**result, "source_sha256": file_hash(SOURCE / "s5i5.py")})
    distinct_actions = ((38, 20), (46, 20), (22, 45), (0, 0), (42, 21))
    checks = []
    for x, y in distinct_actions:
        original = source.S5i5()
        original.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        frame = original.perform_action(ActionInput(id=GameAction.ACTION6, data={"x": x, "y": y}), raw=True)
        checks.append({"x": x, "y": y, "pixels": frame.frame[-1].tolist()})
    write_json(path(1, "secondary_probes.json"), checks)


def native_level():
    layout = read_json(path(1, "visual_probe_layout.json"))
    art = read_json(path(1, "visual_assets.json"))["assets"]
    parts = layout["instances"]
    beams, payloads, goals, controls = [], [], [], []
    for part in parts:
        if role(part["tags"]) != "beam":
            continue
        pixels = part["pixels"]
        cap = (pixels[0][1], pixels[1][0], pixels[-1][1], pixels[1][-1])
        direction = cap.index(3) if 3 in cap else -1
        beams.append({"x": part["x"], "y": part["y"], "length": max(len(pixels), len(pixels[0])) // 3,
                      "color": pixels[1][1], "direction": direction, "parent": -1, "layer": part["layer"]})
    for part in parts:
        kind = role(part["tags"])
        if kind not in ("payload", "goal", "resize", "rotate"):
            continue
        pixels = art[part["name"]]["pixels"]
        item = {key: part[key] for key in ("x", "y", "layer")}
        item["pixels"] = pixels
        if kind == "payload":
            item["carrier"] = next(i for i, beam in enumerate(beams)
                                   if beam["x"] <= item["x"] < beam["x"] + (3 if beam["direction"] % 2 == 0 else 3 * beam["length"])
                                   and beam["y"] <= item["y"] < beam["y"] + (3 * beam["length"] if beam["direction"] % 2 == 0 else 3))
            payloads.append(item)
        elif kind == "goal":
            goals.append(item)
        else:
            item.update(kind=kind, color=next(c for row in pixels for c in row if c in range(6, 16)))
            controls.append(item)
    return {"id": "native-visual-probe", "camera": layout["camera"], "budget": layout["parameters"]["StepCounter"],
            "beams": beams, "payloads": payloads, "goals": goals, "controls": controls}


def field(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def obj(**properties):
    return {"type": "object", "required": list(properties), "properties": properties, "additionalProperties": False}


def array(items, minimum=1):
    return {"type": "array", "minItems": minimum, "items": items}


def protocol():
    cross = {"x": field(-30, 96), "y": field(-30, 96), "layer": field(0, 9)}
    art = {**cross, "pixels": array(array(field(-2, 15)))}
    schema = obj(id={"type": "string", "minLength": 1}, budget=field(1, 300),
                 camera=obj(x={"const": 0}, y={"const": 0}, width={"const": 64}, height={"const": 64},
                            background=field(0, 15), letter_box=field(0, 15)),
                 beams=array(obj(**cross, color=field(6, 15), direction=field(-1, 3), length=field(1, 32),
                                 parent=field(-1, 32))),
                 goals=array(obj(**art)), payloads=array(obj(**art, carrier=field(0, 32))),
                 controls=array(obj(**art, color=field(6, 15), kind={"enum": ["resize", "rotate"]})))
    predicate = lambda kind: {"properties": {"controls": {"contains": {"properties": {"kind": {"const": kind}}}}}}
    exposure = {"resize_set": predicate("resize"), "rotate_set": predicate("rotate"),
                "reject_collision": {"properties": {"beams": {"minItems": 2}}}}
    write_json(path(2, "map_protocol.json"), {"schema_version": "pipeline-new/map-protocol/v1", "game_id": "s5i5",
               "description": "Connected colored adjustable beams, same-color controls, and payload docking.",
               "map_schema": schema, "rule_bindings": {
                   key: {"description": value, "exposure_schema": exposure.get(key, {})} for key, value in RULES.items()},
               "variant_fields": ["/beams", "/payloads", "/goals", "/controls"], "unordered_fields": ["/goals"]})


def beam(x, y, color, direction, length, parent=-1):
    return {"x": x, "y": y, "color": color, "direction": direction, "length": length, "parent": parent, "layer": 0}


def marker(x, y, dock=False):
    pixels = [[13, -1, 13], [-1, -1, -1], [13, -1, 13]] if dock else [[-1, -1, -1], [-1, 13, -1], [-1, -1, -1]]
    return {"x": x, "y": y, "pixels": pixels, "layer": 1}


def control(x, y, color, kind="resize"):
    box = [[2] * (13 if kind == "resize" else 7) for _ in range(7)]
    for row in range(1, 6):
        box[row][1:-1] = [4] * (len(box[row]) - 2)
    if kind == "resize":
        for row in range(1, 6):
            box[row][6] = 3
        box[3][2:5] = [color] * 3
        box[3][8:11] = [color] * 3
        box[2][9] = box[4][9] = color
    else:
        for col, row in ((3, 2), (4, 2), (5, 2), (2, 3), (5, 3), (2, 4), (3, 4), (4, 4)):
            box[row][col] = color
    return {"kind": kind, "x": x, "y": y, "color": color, "pixels": box, "layer": 2}


def board(identifier, beams, payloads, goals, controls, budget):
    camera = dict(x=0, y=0, width=64, height=64, background=5, letter_box=3)
    return {"id": identifier, "camera": camera, "beams": beams,
            "payloads": [{**marker(x, y), "carrier": i} for x, y, i in payloads],
            "goals": [marker(x, y, dock=True) for x, y in goals], "controls": controls, "budget": budget}


def rule_cases(reference):
    resize = board("case-resize", [beam(12, 12, 11, 1, 2)], [(15, 12, 0)], [(18, 12)],
                   [control(12, 45, 11)], 4)
    rotate = board("case-rotate", [beam(12, 12, 11, 1, 2)], [(15, 12, 0)], [(12, 9)],
                   [control(12, 45, 11, "rotate")], 4)
    collision = board("case-collision", [beam(12, 12, 11, 1, 2), beam(18, 12, 14, 0, 1)],
                      [(15, 12, 0)], [(21, 12)], [control(12, 45, 11)], 4)
    cases = []

    def add(name, kind, rule_ids, game, point, before, after, events, status="running", map_id=None):
        binary = f"rule_paths/{name}.bin"
        write_actions(path(2, binary), [encode_click(*point)], wide=True)
        cases.append(dict(id=name, description=name.replace("-", " ").capitalize(), kind=kind, rule_ids=rule_ids,
                          actions_file=binary, action_count=1, seed=0,
                          **({"map_id": map_id} if map_id else {"level": game}),
                          expectations=[{"state": before, "status": "running", "triggered_rules": [],
                                         "available_actions": [6]},
                                        {"state": after, "status": status, "triggered_rules": events,
                                         "available_actions": [] if status != "running" else [6]}]))

    add("dock-by-extension", "interaction", ["click_cost", "resize_set", "dock_payloads"], resize, (22, 48),
        {"remaining": 4, "payloads": [[15, 12, 0]]}, {"remaining": 3, "payloads": [[18, 12, 0]]},
        ["click_cost", "resize_set", "dock_payloads"], "won", resize["id"])
    add("dock-by-rotation", "interaction", ["rotate_set", "dock_payloads"], rotate, (15, 48),
        {"remaining": 4, "payloads": [[15, 12, 0]]}, {"remaining": 3, "payloads": [[12, 9, 90]]},
        ["click_cost", "rotate_set", "dock_payloads"], "won")
    add("rejected-overlap", "trigger", ["reject_collision"], collision, (22, 48),
        {"remaining": 4, "payloads": [[15, 12, 0]]}, {"remaining": 3, "payloads": [[15, 12, 0]]},
        ["click_cost", "reject_collision"])
    add("background-spends-click", "non_trigger", ["resize_set"], resize, (0, 0),
        {"remaining": 4}, {"remaining": 3}, ["click_cost"])
    add("size-floor", "boundary", ["resize_set"], resize, (13, 45),
        {"remaining": 4, "payloads": [[15, 12, 0]]}, {"remaining": 3, "payloads": [[12, 12, 0]]},
        ["click_cost", "resize_set"])
    write_json(path(2, "rule_cases.json"), {"schema_version": "pipeline-new/rule-cases/v2",
               "assumptions": ["Only the sampled first-board controls and the authored local course are modeled."],
               "verification": {key: {"mode": "transition", "rationale": value} for key, value in RULES.items()},
               "cases": cases})
    return [resize, reference]


def reference():
    from arcengine import ActionInput, GameAction

    capture()
    ctx(2)
    probe = native_level()
    write_json(path(2, "visual_probe_map.json"), probe)
    protocol()
    write_json(path(2, "example_maps.json"), {"schema_version": "pipeline-new/example-maps/v1",
                                             "game_id": "s5i5", "maps": rule_cases(probe)})
    write_json(path(2, "check_result.json"), validate(ctx(2)))
    ctx(3)
    path(3, "visual_assets.json").write_bytes(path(1, "visual_assets.json").read_bytes())
    result = validate(ctx(3))
    write_json(path(3, "check_result.json"), result)
    domain = load_game(ctx(3))
    adapter = load_adapter(ctx(3))
    secondary = []
    for check in read_json(path(1, "secondary_probes.json")):
        engine = checked_game(adapter, domain, [probe], 0)
        engine.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        action = encode_click(check["x"], check["y"])
        expected = transition_outcome(domain, domain.initial_game(probe, 0), action).state
        frame = checked_action(engine, adapter, domain, expected, action)
        compare_frame(frame["pixels"], check["pixels"], str(frame["arc_input"]))
        secondary.append({"arc_input": frame["arc_input"], "differing_pixels": 0})
    write_json(path(3, "secondary_probe_results.json"), secondary)
    print(f'Native reset and click matched. {result["region_changed_pixels"]} changed region pixels.', flush=True)


def authored_course():
    return {"title": "S5I5 · Articulated Docks", "levels": [
        board("first-extension", [beam(10, 20, 11, 1, 2)], [(13, 20, 0)], [(19, 20)],
              [control(15, 46, 11)], 9),
        board("paired-extension", [beam(13, 16, 11, 1, 2), beam(35, 18, 14, 0, 2)],
              [(16, 16, 0), (35, 21, 1)], [(25, 16), (35, 27)],
              [control(10, 47, 11), control(37, 47, 14)], 13),
        board("swiveling-pair", [beam(21, 24, 11, 1, 2), beam(39, 25, 11, 1, 2),
                                  beam(47, 9, 14, 3, 2), beam(47, 25, 15, -1, 1)],
              [(24, 24, 0), (42, 25, 1), (47, 9, 2)], [(21, 12), (39, 13), (38, 9)],
              [control(6, 49, 11), control(23, 49, 11, "rotate"), control(39, 49, 14)], 17),
    ]}


def simulate(course):
    from arcengine import ActionInput, GameAction

    context = ctx(7)
    domain, adapter = load_game(context), load_adapter(context)
    _, _, maps, _ = specifications(context)
    results, replays = [], []
    for level in course["levels"]:
        identifier = level["id"]
        maps.validate(level)
        result = prefix_bfs(domain, level, seed=0, max_expansions=75_000, max_seconds=45.0)
        actions = result.pop("actions")
        if result["status"] != "candidate":
            raise ValueError((identifier, result))
        name = f"paths/{identifier}.bin"
        write_actions(path(6, name), actions, wide=True)
        engine = checked_game(adapter, domain, [level], 0)
        state = domain.initial_game(level, 0)
        reset = ActionInput(id=GameAction.RESET)
        initial = engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True))
        frames = [initial]
        audits = [audit_search_actions(domain, state)]
        rules = set()
        for action in actions:
            outcome = transition_outcome(domain, state, action)
            rules.update(outcome.events)
            frames.append(checked_action(engine, adapter, domain, outcome.state, action))
            state = outcome.state
            if not domain.is_terminal(state):
                audits.append(audit_search_actions(domain, state))
        if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state):
            raise ValueError(f"{identifier} failed to win")
        if engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True)) != initial:
            raise ValueError(f"{identifier} did not reset to the original state and image")
        if identifier == "swiveling-pair":
            early_extension = encode_click(16, 52)
            start = domain.initial_game(level, 0)
            rejected = transition_outcome(domain, start, early_extension)
            if "reject_collision" not in rejected.events or rejected.state.beams != start.beams:
                raise ValueError("The blocker must prevent extending the shared beams before rotation")
            checked_action(engine, adapter, domain, rejected.state, early_extension)
            if engine_view(engine, adapter, domain, engine.perform_action(reset, raw=True)) != initial:
                raise ValueError("The rejection probe must reset to the original state and image")
        results.append({"id": identifier, "action_count": len(actions), "action_file": name,
                        "covered_rules": sorted(rules), **result})
        replays.append({"id": identifier, "frames": frames, "click_audits": audits,
                        "engine_state": "WIN", "reset": "passed"})
        print(f"{identifier}: searched {result['expanded_nodes']} states, replayed {len(actions)} actions.", flush=True)
    lengths = [row["action_count"] for row in results]
    if not lengths[0] < lengths[1] < lengths[2]:
        raise ValueError(f"Course difficulty must increase: {lengths}")
    write_json(path(6, "search_results.json"), {"levels": results})
    write_json(path(7, "replay_results.json"), {"levels": replays, "model_api_requests": 0})
    check_campaign(domain, adapter, course["levels"], replays)


def check_campaign(domain, adapter, levels, replays):
    from arcengine import ActionInput, GameAction

    game = checked_game(adapter, domain, levels, 0)
    response = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    action_count = 0
    for index, replay in enumerate(replays):
        if game.level_index != index:
            raise ValueError("Campaign level sequence changed")
        for step in replay["frames"][1:]:
            native = step["arc_input"]
            response = game.perform_action(ActionInput(id=GameAction.from_id(native["id"]),
                                                        data=native["data"]), raw=True)
            compare_frame(response.frame[-1].tolist(), step["pixels"], f"{replay['id']}, action {action_count + 1}")
            action_count += 1
        if game._score != index + 1:
            raise ValueError("Campaign completion counter changed")
        if game.pending_advance:
            game.set_level(index + 1)
    if game.pending_advance or response.state.value != "WIN":
        raise ValueError("The campaign did not end in WIN")
    write_json(path(7, "campaign_result.json"), {"engine_state": "WIN", "levels_completed": game._score,
               "engine_actions": action_count, "frame_parity": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    reference()
    if not args.reference_only:
        ctx(5)
        ctx(6)
        course = authored_course()
        write_json(path(5, "course.json"), course)
        simulate(course)


if __name__ == "__main__":
    main()
