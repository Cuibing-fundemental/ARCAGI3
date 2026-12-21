"""Generate and check the SB26 visual course using the local ARC runtimes."""
from pathlib import Path
import shutil

from pipeline_new.actions import encode_click, read_actions, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.reference_contract import compare_frame
from pipeline_new.runtime import audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE


HERE = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/sb26/7fbdac44"
ASSET_NAMES = {
    "token": "lngftsryyw", "call": "vgszefyyyp", "socket": "susublrply",
    "goal": "quhhhthrri", "goal_backdrop": "uzxwqmkrmk", "selection": "wrqpmmfhup",
    "routine_outline": "qdmvvkvhaz4", "entry_outline": "lnzhvcagos",
}
RULES = {
    "select_card": "Click a program or supply card to select it. Click the same selected card to cancel.",
    "place_card": "Click an empty outline after selecting a card to move the card there.",
    "swap_cards": "A selected card and a card in a program slot can be swapped. Two occupied supply positions switch selection.",
    "run_program": "ACTION5 evaluates the sequence starting at the outlined entry routine.",
    "match_pattern": "The emitted colors must exactly equal the ordered reference sequence.",
    "energy_limit": "Every placement or execution uses one unit of energy. A failed final execution loses.",
    "undo_edit": "ACTION7 restores the previous layout without returning the spent energy.",
    "call_routine": "A hollow colored card expands a secondary routine of the same color. Cycles invalidate execution.",
}
FOLLOW_UP = [
    {"id": 6, "data": {"x": 19, "y": 58}},
    {"id": 6, "data": {"x": 21, "y": 28}},
    {"id": 7, "data": {}},
    {"id": 5, "data": {}},
]


def context(stage):
    work = HERE / f"stage{stage}"
    work.mkdir(exist_ok=True)
    ctx = {
        "stage": stage, "game_id": "sb26", "work": str(work),
        "inputs": {str(i): str(HERE / f"stage{i}") for i in range(1, stage)},
        "require_course_visual": True, "require_search_actions": True, "require_traced_game": True,
        "require_visual_assets": True, "require_reference_contract": True, "reference_preview": False,
    }
    if stage == 1:
        ctx["source_root"] = str(SOURCE)
    return ctx


def extract():
    work = HERE / "stage1"
    src = SOURCE / "sb26.py"
    source = load_module(src)
    license_text = src.read_text().splitlines()[:21]
    (work / "SOURCE_LICENSE.txt").write_text("\n".join(license_text) + "\n", encoding="utf-8")
    names = {"routine": "pkpgflvjel", "supply": "lngftsryyw", "target": "quhhhthrri", "socket": "susublrply"}
    maps = []
    for index, level in enumerate(source.levels, 1):
        entities = []
        width, height = level.grid_size
        for j, sprite in enumerate(level.get_sprites()):
            role = next((role for role, name in names.items() if sprite.name == name or name in sprite.tags), None)
            if role is None or not (0 <= sprite.x < width and 0 <= sprite.y < height):
                continue
            if sprite.name == ASSET_NAMES["call"]:
                role = "call"
            color = int(sprite.pixels[0, 0] if role != "call" else sprite.pixels[1, 1])
            entities.append({"id": f"{role}-{j}", "type": role, "position": [sprite.x, sprite.y],
                             "properties": {"color": color, "width": sprite.width, "height": sprite.height}})
        maps.append({"id": f"source-{index}", "width": width, "height": height,
                     "entities": entities, "initial": {},
                     "goals": [{"output": [item["properties"]["color"] for item in
                                            sorted(entities, key=lambda row: (row["position"][1], row["position"][0]))
                                            if item["type"] == "target"]}],
                     "rule_ids": [], "data": {}})
    write_json(work / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "sb26",
               "maps": maps, "entity_types": {role: {} for role in (*names, "call")}, "assets": {}})
    assets = {}
    for role, source_name in ASSET_NAMES.items():
        sprite = source.sprites[source_name]
        assets[role] = {"description": f"Native {role.replace('_', ' ')} motif.", "roles": [role],
                        "usage": f"Compose according to the current {role.replace('_', ' ')} state.",
                        "pixels": sprite.pixels.tolist(),
                        "metadata": {"source_sprite": source_name, "layer": sprite.layer}}
    write_json(work / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "sb26",
        "summary": "Native program board artwork and ARC palette roles.",
        "palette": PALETTE, "assets": assets,
        "bindings": [{"role": role, "asset_ids": [role], "usage": art["usage"]} for role, art in assets.items()],
        "notes": ["Tile transparency keeps the visible state and click geometry distinct."],
    })
    for kind in ("core", "additional"):
        rules = []
        for i, (key, purpose) in enumerate(RULES.items()):
            if (key == "call_routine") != (kind == "additional"):
                continue
            rules.append({"id": key, "description": purpose, "condition": purpose,
                          "state_changes": [purpose], "execution_order": i, "dependencies": [],
                          "boundary_cases": ["Invalid input keeps the current legal board."],
                          "scope": "logic", "status": "supported", "reachable": True,
                          "exposure_entity_types": []})
        write_json(work / f"{kind}_rules.json", {"schema_version": "pipeline-new/rules/v1", "game_id": "sb26",
                                               "kind": kind, "rules": rules})
    write_json(work / "visual_probe.json", {
        "module": "sb26.py", "factory": "Sb26", "action": {"id": 6, "data": {"x": 19, "y": 58}},
        "purpose": "Select a green supply card and confirm its persistent white selection outline.",
        "region": [16, 55, 24, 63],
    })
    from arcengine import ActionInput, GameAction

    official = source.Sb26()
    official.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    frames = []
    for native in FOLLOW_UP:
        result = official.perform_action(ActionInput(id=GameAction.from_id(native["id"]), data=native["data"]), raw=True)
        frames.append({"arc_input": native, "pixels": result.frame[-1].tolist()})
    write_json(work / "follow_up_expected.json", {"frames": frames})
    return {"source_sha256": file_hash(src)}


def convert_probe():
    layout = read_json(HERE / "stage1/visual_probe_layout.json")
    sprites = [item for item in layout["instances"] if item["visible"]]
    goals = sorted((item for item in sprites if item["name"] == ASSET_NAMES["goal"]), key=lambda item: item["x"])
    tokens = sorted((item for item in sprites if item["name"] == ASSET_NAMES["token"]), key=lambda item: item["x"])
    slots = sorted((item for item in sprites if item["name"] == ASSET_NAMES["socket"]), key=lambda item: item["x"])
    routine, = (item for item in sprites if "pkpgflvjel" in item["tags"])
    return {"id": "selection-reference", "slots": [[item["x"], item["y"]] for item in slots],
            "reserves": [[item["x"], item["y"]] for item in tokens],
            "programs": [{"color": routine["pixels"][0][0], "slots": list(range(len(slots)))}],
            "cards": [None] * len(slots) + [["token", item["pixels"][1][1]] for item in tokens],
            "expected": [item["pixels"][0][0] for item in goals], "reference_x": goals[0]["x"], "energy": 64}


def board(identifier, slots, reserves, programs, colors, expected, energy):
    return {"id": identifier, "slots": slots, "reserves": reserves, "programs": programs,
            "cards": [(["token", item] if type(item) is int else item) for item in colors],
            "expected": expected, "reference_x": 31 - (7 * len(expected)) // 2, "energy": energy}


def intro_board():
    return board("signal-pair", [[26, 26], [32, 26]], [[19, 56], [28, 56], [37, 56]],
                 [{"color": 8, "slots": [0, 1]}], [None, None, 14, 9, 15], [9, 14], 4)


def call_board():
    return board("inline-signal", [[22, 19], [28, 19], [34, 19], [26, 35], [32, 35]],
                 [[17, 56], [25, 56], [33, 56], [41, 56]],
                 [{"color": 8, "slots": [0, 1, 2]}, {"color": 12, "slots": [3, 4]}],
                 [None, ["call", 12], None, None, None, 14, 11, 9, 15],
                 [9, 14, 15, 11], 5)


def authored_course():
    rearrange = board("repair-the-routine", [[22, 28], [28, 28], [34, 28]], [[21, 56], [29, 56], [37, 56]],
                      [{"color": 8, "slots": [0, 1, 2]}], [14, None, None, 11, 15, 9], [11, 14, 15], 5)
    nested = board("crossed-signals", [[22, 19], [28, 19], [34, 19], [26, 35], [32, 35]], [[29, 56]],
                   [{"color": 8, "slots": [0, 1, 2]}, {"color": 12, "slots": [3, 4]}],
                   [14, ["call", 12], 9, 11, None, 15], [9, 14, 11, 15], 5)
    levels = [intro_board(), rearrange, nested]
    notes = [
        {"id": levels[0]["id"], "objective": "Translate the ordered goal tiles into a two-card routine."},
        {"id": levels[1]["id"], "objective": "Relocate a prepositioned card before completing the sequence."},
        {"id": levels[2]["id"], "objective": "Treat the hollow orange card as a call. Recover the four-part signal by cycling misplaced cards through a single supply position."},
    ]
    write_json(HERE / "stage4/design.json", {"levels": notes})
    write_json(HERE / "stage5/course.json", {"title": "Signal Workshop", "levels": levels})
    return levels


def write_contract():
    stage = HERE / "stage2"
    reference = convert_probe()
    write_json(stage / "visual_probe_map.json", reference)
    integer = lambda minimum, maximum: {"type": "integer", "minimum": minimum, "maximum": maximum}
    array = lambda items, low, high: {"type": "array", "items": items, "minItems": low, "maxItems": high}

    def record(**properties):
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    point = array(integer(0, 58), 2, 2)
    color = integer(0, 15)
    card = {"type": "array", "prefixItems": [{"enum": ["token", "call"]}, color], "items": False, "minItems": 2}
    schema = record(id={"type": "string", "minLength": 1}, slots=array(point, 1, 16), reserves=array(point, 1, 12),
                    programs=array(record(color=color, slots=array(integer(0, 15), 1, 7)), 1, 6),
                    cards=array({"anyOf": [{"type": "null"}, card]}, 2, 28),
                    expected=array(color, 1, 9), reference_x=integer(1, 58), energy=integer(1, 64))
    bindings = {name: {"description": desc, "exposure_schema": {}} for name, desc in RULES.items()}
    bindings["call_routine"]["exposure_schema"] = {"properties": {"programs": {"minItems": 2}}, "required": ["programs"]}
    write_json(stage / "map_protocol.json", {"schema_version": "pipeline-new/map-protocol/v1", "game_id": "sb26",
               "description": "Coordinates and ordered routines determine pointer geometry and call expansion.",
               "map_schema": schema, "rule_bindings": bindings, "variant_fields": ["/cards", "/slots", "/programs", "/expected"],
               "unordered_fields": []})
    learner, linked = intro_board(), call_board()
    write_json(stage / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1", "game_id": "sb26",
               "maps": [reference, learner, linked]})
    cases = []
    (stage / "rule_paths").mkdir(exist_ok=True)

    def add(name, kind, rules, level, sequence, checks, description):
        arrays = level["slots"] + level["reserves"]
        actions = [encode_click(arrays[step[0]][0] + 2, arrays[step[0]][1] + 2) if isinstance(step, tuple) else step
                   for step in sequence]
        binary = f"rule_paths/{name}.bin"
        write_actions(stage / binary, actions, wide=True)
        expectations = [{"state": {"selected": selection, "energy": energy}, "status": status,
                         "triggered_rules": events}
                        for selection, energy, status, events in checks]
        cases.append({"id": name, "kind": kind, "description": description, "rule_ids": rules, "map_id": level["id"],
                      "seed": 0, "actions_file": binary, "action_count": len(actions), "expectations": expectations})

    def running(selected, energy, *events):
        return selected, energy, "running", events

    add("construct-and-run", "interaction", ["select_card", "place_card", "run_program", "match_pattern", "energy_limit"],
        learner, [(3,), (0,), (2,), (1,), 5], [
            running(-1, 4), running(3, 4, "select_card"), running(-1, 3, "place_card", "energy_limit"),
            running(2, 3, "select_card"), running(-1, 2, "place_card", "energy_limit"),
            (-1, 1, "won", ["run_program", "energy_limit", "match_pattern"]),
        ], "Program the blue and green outputs in the order shown and test the sequence.")
    add("replace-and-undo", "interaction", ["swap_cards", "undo_edit"], learner, [(3,), (0,), (2,), (0,), 7], [
        running(-1, 4), running(3, 4, "select_card"), running(-1, 3, "place_card", "energy_limit"),
        running(2, 3, "select_card"), running(-1, 2, "swap_cards", "energy_limit"), running(-1, 2, "undo_edit"),
    ], "Replace a filled slot and undo it without refunding the energy cost.")
    add("expand-call", "trigger", ["call_routine"], linked, [(7,), (0,), (5,), (3,), (8,), (4,), (6,), (2,), 5], [
        running(-1, 5), running(7, 5, "select_card"), running(-1, 4, "place_card", "energy_limit"),
        running(5, 4, "select_card"), running(-1, 3, "place_card", "energy_limit"),
        running(8, 3, "select_card"), running(-1, 2, "place_card", "energy_limit"),
        running(6, 2, "select_card"), running(-1, 1, "place_card", "energy_limit"),
        (-1, 0, "won", ["run_program", "energy_limit", "match_pattern", "call_routine"]),
    ], "The orange call emits both secondary colors between the first and last main colors.")
    write_json(stage / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v1", "cases": cases})


def verify():
    stage1 = extract()
    write_json(HERE / "stage1/check_result.json", {**validate(context(1)), **stage1})
    write_contract()
    write_json(HERE / "stage2/check_result.json", validate(context(2)))
    shutil.copyfile(HERE / "stage1/visual_assets.json", HERE / "stage3/visual_assets.json")
    visual = validate(context(3))
    ctx = context(7)
    _, _, maps, _ = specifications(ctx)
    domain = load_game(ctx)
    adapter = load_adapter(ctx)
    from arcengine import ActionInput, GameAction

    reference = read_json(HERE / "stage2/visual_probe_map.json")
    test_game = checked_game(adapter, domain, [reference], 0)
    test_game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    for number, expected in enumerate(read_json(HERE / "stage1/follow_up_expected.json")["frames"], 1):
        native = expected["arc_input"]
        response = test_game.perform_action(ActionInput(id=GameAction.from_id(native["id"]), data=native["data"]), raw=True)
        compare_frame(response.frame[-1].tolist(), expected["pixels"], f"selection and editing sequence action {number}")
    write_json(HERE / "stage3/check_result.json", {**visual, "independent_follow_up_frames": len(FOLLOW_UP)})
    print(f"Stage 3 visual check passed: {visual['differing_pixels']}.", flush=True)
    levels = authored_course()

    searches, replays = [], []
    for level in levels:
        maps.validate(level)
        if errors := domain.validate_level(level):
            raise ValueError(errors)
        initial = domain.initial_game(level, 0)
        result = prefix_bfs(domain, level, max_expansions=250_000, max_seconds=180)
        if result["status"] != "candidate":
            raise ValueError(f"Search for {level['id']} failed: {result}")
        actions = result.pop("actions")
        binary = f"{level['id']}.bin"
        write_actions(HERE / "stage6" / binary, actions, wide=True)
        searches.append({"id": level["id"], "actions_file": binary, "action_count": len(actions), **result})
        print(f"{level['id']}: {len(actions)} moves, {result['expanded_nodes']} expanded.", flush=True)
        game = checked_game(adapter, domain, [level], 0)
        reset = ActionInput(id=GameAction.RESET)
        frames = [engine_view(game, adapter, domain, game.perform_action(reset, raw=True))]
        states = [initial]
        state = initial
        events = []
        for action in read_actions(HERE / "stage6" / binary, len(actions)):
            outcome = transition_outcome(domain, state, action)
            state = outcome.state
            events.extend(outcome.events)
            frames.append(checked_action(game, adapter, domain, state, action))
            if not domain.is_terminal(state):
                states.append(state)
        restored = engine_view(game, adapter, domain, game.perform_action(reset, raw=True))
        if frames[-1]["engine_state"] != "WIN" or restored != frames[0]:
            raise ValueError(f"Engine failed win or reset for {level['id']}.")
        replays.append({"id": level["id"], "frames": frames, "action_count": len(actions), "reset": "passed",
                        "triggered_rules": sorted(set(events)), "click_audits": [audit_search_actions(domain, state) for state in states]})
    counts = [row["action_count"] for row in searches]
    if counts != sorted(set(counts)):
        raise ValueError(f"Solution lengths must strictly increase. Found {counts}.")
    write_json(HERE / "stage6/search_results.json", {"levels": searches})
    write_json(HERE / "stage7/replay_results.json", {"levels": replays, "model_api_calls": 0})


if __name__ == "__main__":
    verify()
