"""Build and verify the LS20 visual course with local tools and native ARC only."""
from pathlib import Path
import shutil

from pipeline_new.actions import read_actions, write_actions
from pipeline_new.common import ROOT, digest, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE


COURSE = Path(__file__).resolve().parent
ENVIRONMENTS = ROOT.parent / "Kaggle-Starter/environment_files"
SOURCE = ENVIRONMENTS / "official/ls20/9607627b"
HISTORY = ENVIRONMENTS / "custom/ls20/unit1"
COLORS = (12, 9, 14, 8)
MOTIFS = {
    "wall": "ihdgageizm", "portal": "rjlbuycveu", "portal_underlay": "nszegiawib",
    "tutorial_border": "vjotnebuqo", "player": "sfqyzhzkij", "indicator_backdrop": "eqatonpohu",
    "trim": "xvrpzkggig", "rotation": "rhsxkxzdjz", "shape": "mkjdaccuuf",
    "color": "soyhouuebz", "refill": "npxgalaybz",
    **{f"shape_{index}": name for index, name in enumerate(
        ("gngifvjddu", "fywfjzkxlm", "mkfbgalsbe", "nnjhdcanjk", "grcpfuizfp", "ubspnhafvq")
    )},
}
DESCRIPTIONS = {
    "move_player": "An arrow action attempts a five-native-pixel move.",
    "block_step": "A wall or portal mismatch prevents displacement.",
    "spend_step": "A move attempt may consume the board's current step resource.",
    "lose_life": "Negative step resources remove one life and restore the board if lives remain.",
    "claim_goal": "Arrive at each portal with the required shape, palette color, and rotation.",
    "change_attributes": "Standing on a modifier advances its corresponding shape, color, or rotation cycle.",
    "refill_steps": "Consuming a refill restores the full current map's step budget.",
}
EXTRA = {"change_attributes": "triggers", "refill_steps": "refills"}


def stage(number):
    work = COURSE / f"stage{number}"
    work.mkdir(exist_ok=True)
    return work


def context(number):
    result = {"stage": number, "game_id": "ls20", "work": str(stage(number)),
              "inputs": {str(i): str(stage(i)) for i in range(1, number)},
              "require_traced_game": True, "require_search_actions": True, "require_visual_assets": True,
              "require_course_visual": True, "reference_preview": False}
    if number == 1:
        result["source_root"] = str(SOURCE)
    return result


def verify_stage(number):
    result = validate(context(number))
    write_json(stage(number) / "check_result.json", result)
    print(f"Stage {number}: passed", flush=True)
    return result


def extract():
    native = load_module(SOURCE / "ls20.py")
    assets = {}
    for role, name in MOTIFS.items():
        sprite = native.sprites[name]
        description = f"Native LS20 {role.replace('_', ' ')} artwork."
        assets[role] = {"description": description, "roles": [role], "usage": description,
                        "pixels": sprite.pixels.tolist(), "metadata": {"sprite_name": name, "layer": sprite.layer}}
    write_json(stage(1) / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "ls20",
        "summary": "Shared native tile, modifier, portal, avatar, and HUD role artwork.",
        "palette": PALETTE, "assets": assets,
        "bindings": [{"role": role, "asset_ids": [role], "usage": item["usage"]} for role, item in assets.items()],
    })
    rules = {"core": [], "additional": []}
    for ordinal, (rule, description) in enumerate(DESCRIPTIONS.items()):
        rules["additional" if rule in EXTRA else "core"].append(
            {"id": rule, "description": description, "condition": "An arrow is pressed during play.",
             "state_changes": [description], "execution_order": ordinal, "dependencies": [],
             "boundary_cases": ["Check walls, available resources, and the currently occupied tile."],
             "status": "supported", "reachable": True, "exposure_entity_types": []}
        )
    for kind, rows in rules.items():
        write_json(stage(1) / f"{kind}_rules.json",
                   {"schema_version": "pipeline-new/rules/v1", "game_id": "ls20", "kind": kind, "rules": rows})
    source_maps = []
    for i, level in enumerate(native.levels, 1):
        width, height = level.grid_size
        source_maps.append({"id": f"source-{i}", "width": width, "height": height, "entities": [],
                            "initial": {"step_budget": level.get_data("StepCounter")},
                            "goals": [{"description": "Match the required shape, color, and rotation at each portal."}],
                            "rule_ids": [], "data": {"role_inventory": sorted({s.name for s in level.get_sprites()})}})
    write_json(stage(1) / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "ls20",
               "entity_types": {}, "assets": {}, "maps": source_maps})
    write_json(stage(1) / "visual_probe.json", {
        "module": "ls20.py", "factory": "Ls20", "action": {"id": 1, "data": {}},
        "purpose": "Move the avatar one tile upward and decrement the movement meter.",
        "region": [34, 40, 39, 50],
    })
    license_source = (SOURCE / "ls20.py").read_text(encoding="utf-8").splitlines()[:21]
    (stage(1) / "LICENSE.txt").write_text("\n".join(line.removeprefix("#").removeprefix(" ")
                                                     for line in license_source) + "\n", encoding="utf-8")


def board(identifier, start, attrs, walls, goals, triggers, budget, *, refills=(), hint_skip=False,
          decorations=(), decrement=1, life_budget=3):
    return {"id": identifier, "start": list(start), "start_attrs": list(attrs), "walls": list(walls),
            "goals": [{"at": list(point), "attrs": list(wanted)} for point, wanted in goals],
            "triggers": [{"at": list(point), "kind": kind} for point, kind in triggers],
            "refills": [list(point) for point in refills],
            "step_budget": budget, "life_budget": life_budget, "decrement": decrement, "hint_skip": hint_skip,
            "view": {"decorations": [{"at": list(point), "role": role, "rotation": rotation}
                                      for point, role, rotation in decorations]}}


def original_probe():
    scene = read_json(stage(1) / "visual_probe_layout.json")
    params = scene["parameters"]
    sprites = scene["instances"]
    by_name = {name: [item for item in sprites if item["name"] == motif] for name, motif in MOTIFS.items()}

    def points(role):
        return [[item["x"], item["y"]] for item in by_name[role]]

    goal_attrs = (params["kvynsvxbpi"], COLORS.index(params["GoalColor"]), params["GoalRotation"] // 90)
    player_attrs = (params["StartShape"], COLORS.index(params["StartColor"]), params["StartRotation"] // 90)
    decorations = [((item["x"], item["y"]), role, item["rotation"])
                   for role in ("portal_underlay", "tutorial_border") for item in by_name[role] if item["visible"]]
    return board("official-ls20-first-probe", points("player")[0], player_attrs, points("wall"),
                 [(points("portal")[0], goal_attrs)], [(point, kind) for kind in ("shape", "color", "rotation")
                                                       for point in points(kind)], params["StepCounter"],
                 refills=points("refill"), hint_skip=True, decorations=decorations)


def previous_board(reference):
    package = read_json(HISTORY / "package.json")
    level = package["levels"][0]
    initial = level["initial_player_state"]
    décor = [(row["at"], row["role"], row["rotation"]) for row in reference["view"]["decorations"]
             if row["role"] == "portal_underlay"]
    retained = board("unit1-l1", initial["position"], (initial["shape"], initial["color"], initial["rotation"]),
                     [row["position"] for row in level["walls"]],
                     [(row["position"], row["attributes"]) for row in level["goal_specs"]],
                     [(row["position"], row["type"]) for row in level["trigger_instances"]],
                     level["step_budget"], refills=[row["position"] for row in level["refill_instances"]],
                     hint_skip=level["hint_mode"] == "match_hint", decorations=décor,
                     decrement=level["steps_decrement"], life_budget=level["life_budget"])
    return retained, level


def integer(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def vector(*parts):
    return {"type": "array", "prefixItems": list(parts), "minItems": len(parts), "maxItems": len(parts)}


def records(**items):
    return {"type": "object", "properties": items, "required": list(items), "additionalProperties": False}


def array(item, min_count=0, max_count=256):
    return {"type": "array", "items": item, "minItems": min_count, "maxItems": max_count}


def evidence_board():
    route = [[x, 20] for x in range(10, 36, 5)]
    walls = blocked_except(route)
    return board("rule-example", route[0], (0, 0, 0), walls, [(route[-1], (1, 1, 1))],
                 list(zip(route[1:4], ("rotation", "color", "shape"))), 9, refills=[route[4]])


def configure_contract(probe):
    cell = vector(integer(0, 59), integer(0, 59))
    attrs = vector(integer(0, 5), integer(0, 3), integer(0, 3))
    decor = records(at=cell, role={"enum": ["portal_underlay", "tutorial_border"]},
                    rotation={"enum": [0, 90, 180, 270]})
    schema = records(
        id={"type": "string", "minLength": 1}, start=cell, start_attrs=attrs, walls=array(cell),
        goals=array(records(at=cell, attrs=attrs), 1, 8),
        triggers=array(records(at=cell, kind={"enum": ["shape", "color", "rotation"]})),
        refills=array(cell), step_budget=integer(1, 43), decrement=integer(1, 4), life_budget=integer(1, 3),
        hint_skip={"type": "boolean"}, view=records(decorations=array(decor)),
    )
    bindings = {key: {"description": value, "exposure_schema": {
        "properties": {EXTRA[key]: {"minItems": 1}}} if key in EXTRA else {}}
        for key, value in DESCRIPTIONS.items()}
    write_json(stage(2) / "map_protocol.json", {
        "schema_version": "pipeline-new/map-protocol/v1", "game_id": "ls20",
        "description": "Native pixel coordinates for five-pixel tiles, with dynamic attribute and budget overlays.",
        "map_schema": schema, "rule_bindings": bindings, "variant_fields": ["/walls", "/goals", "/triggers", "/refills"],
    })
    example = evidence_board()
    write_json(stage(2) / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1",
               "game_id": "ls20", "maps": [example]})
    write_json(stage(2) / "visual_probe_map.json", probe)
    write_actions(stage(2) / "solve_example.bin", [4] * 5)
    write_actions(stage(2) / "budget_example.bin", [3, 3])
    start_state = {"position": [10, 20], "attrs": [0, 0, 0], "remaining": 9, "lives": 3}
    rows = [
        (start_state, "running", []),
        ({"position": [15, 20], "attrs": [0, 0, 1], "remaining": 8}, "running",
         ["move_player", "change_attributes", "spend_step"]),
        ({"position": [20, 20], "attrs": [0, 1, 1], "remaining": 7}, "running",
         ["move_player", "change_attributes", "spend_step"]),
        ({"position": [25, 20], "attrs": [1, 1, 1], "remaining": 6}, "running",
         ["move_player", "change_attributes", "spend_step"]),
        ({"position": [30, 20], "remaining": 9, "spent_refills": 1}, "running",
         ["move_player", "refill_steps"]),
        ({"position": [35, 20], "remaining": 8, "claimed": 1}, "won",
         ["move_player", "claim_goal", "spend_step"]),
    ]
    drained = {**example, "id": "budget-rule-example", "step_budget": 1}
    budget_states = [
        ({**start_state, "remaining": 1}, "running", []),
        ({**start_state, "remaining": 0}, "running", ["block_step", "spend_step"]),
        ({**start_state, "remaining": 1, "lives": 2}, "running", ["block_step", "spend_step", "lose_life"]),
    ]
    templates = [("modifier-refill-portal", "solve_example.bin", rows, {
                     "map_id": example["id"], "rule_ids": ["move_player", "change_attributes", "spend_step",
                                                             "refill_steps", "claim_goal"]}),
                 ("blocked-at-budget-boundary", "budget_example.bin", budget_states, {
                     "level": drained, "rule_ids": ["block_step", "lose_life"]})]
    cases = [{"id": name, "description": name.replace("-", " "), "kind": "interaction", **mapping,
              "actions_file": path, "action_count": len(states) - 1,
              "expectations": [{"state": state, "status": status, "triggered_rules": events}
                               for state, status, events in states]}
             for name, path, states, mapping in templates]
    write_json(stage(2) / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v1", "cases": cases})


def blocked_except(points):
    open_cells = set(map(tuple, points))
    return [[x, y] for x in range(0, 60, 5) for y in range(0, 60, 5) if (x, y) not in open_cells]


def axis_steps(*corners):
    route = [corners[0]]
    for start, end in zip(corners, corners[1:]):
        x, y = start
        dx = 5 if end[0] > x else -5 if end[0] < x else 0
        dy = 5 if end[1] > y else -5 if end[1] < y else 0
        if dx and dy:
            raise ValueError("Route corners must share one coordinate.")
        while (x, y) != end:
            x, y = x + dx, y + dy
            route.append((x, y))
    return route


def newer_boards():
    first = axis_steps((10, 35), (30, 35), (30, 15), (50, 15))
    color_detour = axis_steps((20, 35), (20, 45), (10, 45))
    second = axis_steps((10, 45), (35, 45), (35, 30), (10, 30), (10, 15), (50, 15))
    shape_detour = axis_steps((25, 45), (25, 55), (15, 55))
    refill_detour = axis_steps((25, 30), (25, 25), (20, 25))
    return [
        board("chromatic-corner", first[0], (3, 1, 0), blocked_except(first + color_detour),
              [(first[-1], (3, 2, 1))], [(color_detour[-1], "color"), ((30, 20), "rotation")], 25),
        board("three-phase-lock", second[0], (1, 2, 0), blocked_except(second + shape_detour + refill_detour),
              [((35, 35), (2, 2, 0)), (second[-1], (2, 3, 1))],
              [(shape_detour[-1], "shape"), ((10, 20), "color"), ((30, 15), "rotation")],
              20, refills=[refill_detour[-1]]),
    ]


def replay(level, path, domain, adapter):
    from arcengine import ActionInput, GameAction

    game = checked_game(adapter, domain, [level], 0)
    raw = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    frames = [engine_view(game, adapter, domain, raw)]
    state = domain.initial_game(level, 0)
    events = set()
    for action in read_actions(path):
        result = transition_outcome(domain, state, action)
        state = result.state
        events.update(result.events)
        frames.append(checked_action(game, adapter, domain, state, action))
    if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(state):
        raise ValueError(f"Native ARC did not reach WIN for {level['id']}")
    reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    if engine_view(game, adapter, domain, reset) != frames[0]:
        raise ValueError(f"RESET did not restore {level['id']}")
    return {"id": level["id"], "frames": frames, "reset_verified": True,
            "action_count": len(frames) - 1, "replayed_events": sorted(events)}


def historical_parity(legacy_level, output):
    from arcengine import ActionInput, GameAction

    history = load_module(HISTORY / "adapter.py")
    original = history.game_for(legacy_level)
    reset = original.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    compare_frame(output["frames"][0]["pixels"], reset.frame[-1].tolist(), "historical reset")
    last = len(output["frames"]) - 1
    for i, frame in enumerate(output["frames"][1:], 1):
        native = frame["arc_input"]["id"]
        response = original.perform_action(ActionInput(id=GameAction.from_id(native)), raw=True)
        if i != last:
            compare_frame(frame["pixels"], response.frame[-1].tolist(), f"historical move {i}")
            if response.state.value != frame["engine_state"]:
                raise ValueError(f"Historical terminal state changes at move {i}")
        elif response.state.value != "WIN":
            raise ValueError("The retained level must finish on the same final action.")
    return {"entry": "ls20-unit1", "level_id": "L1", "package_sha256": file_hash(HISTORY / "package.json"),
            "map_sha256": digest(legacy_level), "compared_frames": last, "differing_pixels": 0,
            "terminal_move": last, "stage7_contract": "historical_entry_and_v6_are_independently_replayed"}


def verify_continuous(domain, adapter, levels, rows):
    from arcengine import ActionInput, GameAction

    game = checked_game(adapter, domain, levels, 0)
    reset = ActionInput(id=GameAction.RESET)
    initial = game.perform_action(reset, raw=True).frame[-1].tolist()
    compare_frame(initial, rows[0]["frames"][0]["pixels"], "continuous course start")
    for index, row in enumerate(rows, 1):
        for expected in row["frames"][1:]:
            arc_input = expected["arc_input"]
            action = ActionInput(id=GameAction.from_id(arc_input["id"]), data=arc_input["data"])
            response = game.perform_action(action, raw=True)
            compare_frame(response.frame[-1].tolist(), expected["pixels"],
                          f"continuous level {index} move {arc_input['id']}")
        if game._score != index or game.pending_advance != (index < len(rows)):
            raise ValueError("The ARC course did not advance through its verified levels in order.")
    if response.state.value != "WIN":
        raise ValueError("The continuous course does not reach WIN.")
    ending = game.perform_action(reset, raw=True).frame[-1].tolist()
    if game.level_index:
        raise ValueError("Reset did not return to the first course level.")
    compare_frame(ending, initial, "continuous course reset")
    return {"engine_state": response.state.value, "levels_completed": len(rows), "reset_verified": True}


def main():
    extract()
    verify_stage(1)
    probe = original_probe()
    configure_contract(probe)
    verify_stage(2)
    shutil.copyfile(stage(1) / "visual_assets.json", stage(3) / "visual_assets.json")
    visual = verify_stage(3)
    retained, historical_map = previous_board(probe)
    ctx = context(6)
    _, _, protocol, _ = specifications(ctx)
    domain, adapter = load_game(ctx), load_adapter(ctx)
    levels = [retained, *newer_boards()]
    searches, results = [], []
    for level in levels:
        protocol.validate(level)
        if issues := domain.validate_level(level):
            raise ValueError(f"{level['id']}: {issues}")
        found = prefix_bfs(domain, level, seed=0, max_expansions=200_000, max_seconds=150)
        if found["status"] != "candidate":
            raise ValueError(f"{level['id']} search did not finish: {found}")
        actions = found.pop("actions")
        path = stage(6) / (level["id"] + ".bin")
        write_actions(path, actions)
        searches.append({**found, "id": level["id"], "action_count": len(actions), "actions_file": path.name,
                         "path_sha256": file_hash(path)})
        result = replay(level, path, domain, adapter)
        results.append(result)
        print(f"{level['id']}: BFS {len(actions)}, ARC WIN and RESET", flush=True)
    lengths = [row["action_count"] for row in searches]
    if any(first >= second for first, second in zip(lengths, lengths[1:])):
        raise ValueError("Shortest solutions must increase from level to level.")
    retained_check = historical_parity(historical_map, results[0])
    course_check = verify_continuous(domain, adapter, levels, results)
    without_refill = {**levels[-1], "id": "refill-necessity-check", "refills": []}
    necessity = prefix_bfs(domain, without_refill, seed=0, max_expansions=200_000, max_seconds=150)
    if necessity["status"] != "unsolvable" or not necessity["queue_exhausted"]:
        raise ValueError("The advanced course must require its step refill.")
    course_check["refill_necessity"] = {key: necessity[key]
                                        for key in ("status", "reason", "expanded_nodes", "queue_exhausted")}
    write_json(stage(5) / "course.json", {"title": "Shape Routes", "levels": levels})
    write_json(stage(6) / "search_results.json", {"levels": searches})
    write_json(stage(7) / "replay_results.json", {"status": "passed", "levels": results,
               "visual_acceptance": visual, "historical_parity": retained_check, "continuous_course": course_check,
               "model_api_calls": 0})


if __name__ == "__main__":
    main()
