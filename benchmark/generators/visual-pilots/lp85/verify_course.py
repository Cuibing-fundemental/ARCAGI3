"""Generate LP85 artifacts and exercise the common v6 and ARC runtime gates."""
from pathlib import Path
import shutil

from pipeline_new.actions import encode_click, read_actions, write_actions
from pipeline_new.common import ROOT, file_hash, load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome
from pipeline_new.runtime import (
    audit_search_actions, checked_action, checked_game, engine_view, load_adapter, load_game, validate,
)
from pipeline_new.search import prefix_bfs
from pipeline_new.validation import specifications
from pipeline_new.visual_assets import PALETTE


PILOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/lp85/305b61c3"
RULES = {
    "rotate_track": "A control moves each tile on its indexed closed track one position in its direction.",
    "spend_turn": "A valid press that leaves at least one dock unsatisfied consumes one unit of budget.",
    "match_docks": "Finish when a tile of the specified palette index occupies each matching dock.",
    "exhaust_budget": "A valid nonwinning press that consumes the last unit ends the puzzle.",
}
CORES = tuple(RULES)
MOTIFS = {
    "tile": ("ekpijbeoel", "tile", "Two-by-two source tile tinted with the current palette value."),
    "dock_yellow": ("bghvgbtwcb", "dock", "Yellow source corners identify a yellow destination."),
    "dock_orange": ("fdgmtkfrxl", "dock", "Orange source corners identify an orange destination."),
    "switch_left": ("ahdesifykt", "switch", "The red source button rotates a track counterclockwise."),
    "switch_right": ("zpxgvxwdex", "switch", "The green source button rotates a track clockwise."),
}


def stage(number):
    path = PILOT / f"stage{number}"
    path.mkdir(exist_ok=True)
    return path


def context(number):
    ctx = {"game_id":"lp85", "stage":number, "work":str(stage(number)),
           "inputs": {str(i):str(stage(i)) for i in range(1, number)},
           "require_traced_game":True, "require_search_actions":True,
           "require_visual_assets":True, "require_course_visual":True, "reference_preview":False}
    if number == 1:
        ctx["source_root"] = str(SOURCE)
    return ctx


def verify(number):
    result = validate(context(number))
    write_json(stage(number) / "check_result.json", result)
    print(f"Stage {number} passed", flush=True)
    return result


def configure_extraction():
    original = load_module(SOURCE / "lp85.py")
    rule_rows = [dict(id=key, description=summary, condition="The puzzle is running.",
                      state_changes=[summary], execution_order=index, dependencies=[],
                      boundary_cases=["A click outside the controls leaves the current state unchanged."],
                      status="supported", reachable=True, exposure_entity_types=[])
                 for index, (key, summary) in enumerate(RULES.items())]
    for kind, rules in (("core", rule_rows), ("additional", [])):
        write_json(stage(1) / f"{kind}_rules.json",
                   dict(schema_version="pipeline-new/rules/v1", game_id="lp85", kind=kind, rules=rules))
    rows = []
    for i, level in enumerate(original.levels, 1):
        width, height = level.grid_size
        rows.append({"id": f"source-{i}", "width": width, "height": height, "entities": [],
                     "initial": {"move_limit":level.get_data("StepCounter")},
                     "goals": [{"description":"Match the moving colored tiles with the corresponding docks."}],
                     "rule_ids":list(CORES), "data":{"sprite_count":len(level.get_sprites())}})
    write_json(stage(1) / "maps.json",
               dict(schema_version="pipeline-new/maps/v1", game_id="lp85", entity_types={}, assets={}, maps=rows))
    write_json(stage(1) / "visual_probe.json", {
        "module":"lp85.py", "factory":"Lp85",
        "action":{"id":6, "data":{"x":58, "y":31}},
        "purpose":"Press the clockwise button and observe the yellow tile move one slot right.",
        "region":[42,19,52,23],
    })
    assets, bindings = {}, {}
    for key, (source_key, role, description) in MOTIFS.items():
        pixels = original.sprites[source_key].pixels.tolist()
        assets[key] = dict(pixels=pixels, description=description, roles=[role], usage=description,
                           metadata={"source_sprite_name":source_key})
        bindings.setdefault(role, []).append(key)
    write_json(stage(1) / "visual_assets.json",
               dict(schema_version="pipeline-new/visual-assets/v1", game_id="lp85",
                    summary="Source role artwork for each rotation direction and dock color.",
                    palette=PALETTE, assets=assets,
                    bindings=[dict(role=role, asset_ids=keys, usage=f"Render the current {role} role.")
                              for role, keys in bindings.items()]))
    license_header = (SOURCE / "lp85.py").read_text().splitlines()[:21]
    (stage(1) / "LICENSE.txt").write_text("\n".join(line.removeprefix("#").removeprefix(" ")
                                                   for line in license_header) + "\n", encoding="utf-8")
    write_json(stage(1) / "source_provenance.json", {"revision":"305b61c3", "sha256":file_hash(SOURCE / "lp85.py"),
                  "scope":"Read-only, local one-action compatibility validation."})
    return dict(tracks=original.izutyjcpih[original.levels[0].get_data("level_name")],
                level_count=len(original.levels))


def calibration(calibration_geometry):
    layout = read_json(stage(1) / "visual_probe_layout.json")
    width, height = layout["grid_size"]
    paths = calibration_geometry["tracks"]
    routes = [tuple(point for _, point in sorted((order, (x * 3, y * 3))
               for y, row in enumerate(grid) for x, order in enumerate(row) if order > 0))
              for grid in paths.values()]
    cells = sorted({point for route in routes for point in route})
    tracks = [[cells.index(point) for point in route] for route in routes]
    pieces = [-1] * len(cells)
    controls, docks = [], []
    assets = read_json(stage(1) / "visual_assets.json")["assets"]
    for item in layout["instances"]:
        if not item["visible"]:
            continue
        tag = item["tags"][0]
        x, y, pixels = item["x"], item["y"], item["pixels"]
        if tag.startswith("button_"):
            _, path, direction = tag.split("_")
            art = assets["switch_right" if direction == "R" else "switch_left"]["pixels"]
            if pixels != art:
                raise ValueError("The source switch does not match its shared role artwork.")
            controls.append([x, y, len(pixels[0]), len(pixels), list(paths).index(path),
                             1 if direction == "R" else -1])
        elif tag in ("bghvgbtwcb", "fdgmtkfrxl"):
            color = 11 if tag == "bghvgbtwcb" else 12
            art = assets["dock_yellow" if color == 11 else "dock_orange"]["pixels"]
            if pixels != art:
                raise ValueError("The source dock does not match its shared role artwork.")
            docks.append([cells.index((x+1,y+1)), color])
        else:
            pieces[cells.index((x,y))] = pixels[0][0]
    return dict(id="native-render-sample", viewport=[width,height], cells=cells, tracks=tracks,
                controls=controls, docks=docks, pieces=pieces, move_limit=layout["parameters"]["StepCounter"],
                style=dict(background=layout["camera"]["background"], letter_box=layout["camera"]["letter_box"],
                           track_inks=[None]*len(tracks),
                           page_count=calibration_geometry["level_count"], page=0))


def rectangle(xs, ys):
    return ([(x, ys[0]) for x in xs] + [(xs[-1], y) for y in ys[1:]] +
            [(x, ys[-1]) for x in xs[-2::-1]] + [(xs[0], y) for y in ys[-2:0:-1]])


def board(name, paths, switches, targets, tiles, limit, page, viewport=(32,24)):
    cells = sorted(set(point for path in paths for point in path), key=lambda point:(point[1], point[0]))
    hues = [9, 15, 14]
    track_inks = hues[:len(paths)]
    controls = []
    for track, ((left_x,left_y),(right_x,right_y)) in enumerate(switches):
        for direction, (x, y) in ((-1,(left_x,left_y)), (1,(right_x,right_y))):
            controls.append([x,y,3,4,track,direction])
    return dict(id=name, viewport=list(viewport), cells=[list(cell) for cell in cells],
                tracks=[[cells.index(point) for point in path] for path in paths],
                controls=controls, docks=[[cells.index(point),color] for point,color in targets],
                pieces=[tiles.get(cell, -1) for cell in cells], move_limit=limit,
                style=dict(background=4, letter_box=5, track_inks=track_inks, page_count=3, page=page))


def example_board():
    path = rectangle([8, 11], [7, 10])
    return board("four-cell-rule-example", [path], [((1, 8),(24, 8))],
                 [(path[2],11)], {path[0]:11}, 3, 1)


def integer(lo, hi):
    return dict(type="integer", minimum=lo, maximum=hi)


def array(item, low, high, **other):
    return dict(type="array", items=item, minItems=low, maxItems=high, **other)


def record(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def configure_contract(reference):
    point = array(integer(0, 63), 2, 2)
    slot = integer(0, 255)
    style = record(background=integer(0,15), letter_box=integer(0,15),
                   track_inks=array({"type":["integer","null"], "minimum":0,"maximum":15}, 1, 16),
                   page_count=integer(1, 10), page=integer(0, 10))
    control = {"type":"array", "prefixItems":[integer(0,63),integer(0,63),{"const":3},{"const":4},
                                                integer(0,15),{"enum":[-1,1]}],
               "minItems":6, "maxItems":6}
    dock = {"type":"array", "prefixItems":[slot, {"enum":[11,12]}], "minItems":2, "maxItems":2}
    schema = record(id={"type":"string","minLength":1}, viewport=array(integer(4,64),2,2),
                    cells=array(point,2,256,uniqueItems=True),
                    tracks=array(array(slot,2,256,uniqueItems=True),1,16),
                    controls=array(control,1,32), docks=array(dock,1,16),
                    pieces=array(integer(-1,15),2,256), move_limit=integer(1,256), style=style)
    write_json(stage(2) / "map_protocol.json", dict(schema_version="pipeline-new/map-protocol/v1", game_id="lp85",
                description="Coordinate-indexed loops with shared slots and palette docks.",
                map_schema=schema, rule_bindings={rule:dict(description=RULES[rule],exposure_schema={}) for rule in CORES},
                variant_fields=["/tracks","/docks","/pieces"]))
    example = example_board()
    write_json(stage(2) / "example_maps.json", dict(schema_version="pipeline-new/example-maps/v1",
               game_id="lp85", maps=[example]))
    write_json(stage(2) / "visual_probe_map.json", reference)
    codes = [encode_click(50, 26), encode_click(3,26)]
    path = stage(2) / "rule_paths"
    path.mkdir(exist_ok=True)
    start = {"state":{"remaining":3}, "status":"running", "triggered_rules":[]}
    intermediate = {"state":{"remaining":2}, "status":"running", "triggered_rules":["rotate_track","spend_turn"]}
    win = {"state":{"remaining":2}, "status":"won", "triggered_rules":["rotate_track","match_docks"]}
    loss = {"state":{"remaining":0}, "status":"lost",
            "triggered_rules":["rotate_track","spend_turn","exhaust_budget"]}
    win_path = "rule_paths/reach-dock.bin"
    loss_path = "rule_paths/limit.bin"
    miss_path = "rule_paths/miss.bin"
    write_actions(stage(2)/win_path, [codes[0],codes[0]])
    write_actions(stage(2)/loss_path, [codes[1]])
    write_actions(stage(2)/miss_path, [encode_click(39,39)])
    short = {**example, "id":"one-move-budget", "move_limit":1}
    cases = [
        dict(id="reach-dock", description="Two presses deliver the tile while charging only the first.",
             kind="interaction", rule_ids=list(CORES[:-1]), map_id=example["id"], actions_file=win_path, action_count=2,
             expectations=[start,intermediate,win]),
        dict(id="budget-expires", description="The remaining budget reaches zero away from the target.",
             kind="trigger", rule_ids=["exhaust_budget"], level=short, actions_file=loss_path, action_count=1,
             expectations=[{**start, "state":{"remaining":1}},loss]),
        dict(id="outside-control", description="A blank-board click does not consume a turn.",
             kind="non_trigger", rule_ids=["spend_turn"], map_id=example["id"], actions_file=miss_path, action_count=1,
             expectations=[start,start]),
    ]
    write_json(stage(2) / "rule_cases.json", dict(schema_version="pipeline-new/rule-cases/v1",cases=cases))


def qualify_reference():
    geometry = configure_extraction()
    verify(1)
    configure_contract(calibration(geometry))
    verify(2)
    shutil.copyfile(stage(1)/"visual_assets.json",stage(3)/"visual_assets.json")
    return verify(3)


def original_levels():
    orbit = rectangle([6,9,12,15,18,21,24],[6,9,12,15,18])
    separated_left = rectangle([6,9,12],[6,9,12,15,18])
    separated_right = rectangle([19,22,25],[6,9,12,15,18])
    shared_left = rectangle([5,8,11,14,17],[6,9,12,15,18])
    shared_right = rectangle([14,17,20,23,26],[9,12,15,18,21])
    return [
        board("orbit-station", [orbit], [((1,10),(27,10))], [(orbit[3],11)],
              {orbit[0]:11, orbit[8]:1, orbit[12]:10, orbit[16]:2}, 9, 1, (32,28)),
        board("paired-orbits", [separated_left,separated_right], [((4,1),(11,1)),((18,22),(25,22))],
              [(separated_left[3],11),(separated_right[4],12)],
              {separated_left[0]:11, separated_right[0]:12, separated_left[7]:1, separated_right[8]:2}, 13,2,(32,28)),
        board("orbit-junction", [shared_left,shared_right], [((5,0),(12,0)),((17,23),(24,23))],
              [((26,12),11),((11,18),12)],
              {shared_left[0]:11, shared_right[6]:12}, 19,3,(32,28)),
    ]


def replay(domain, adapter, level, path):
    from arcengine import ActionInput, GameAction

    game = checked_game(adapter, domain, [level], 0)
    initial = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    frames = [engine_view(game, adapter, domain, initial)]
    current = domain.initial_game(level, 0)
    audits = [audit_search_actions(domain, current)]
    for index, action in enumerate(read_actions(path), 1):
        current = transition_outcome(domain, current, action).state
        frames.append(checked_action(game, adapter, domain, current, action))
        if index == 1 and not domain.is_terminal(current):
            audits.append(audit_search_actions(domain, current))
    if frames[-1]["engine_state"] != "WIN" or not domain.is_goal(current):
        raise ValueError(f"Engine did not complete {level['id']}")
    reset = game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
    if engine_view(game, adapter, domain, reset) != frames[0]:
        raise ValueError(f"Reset does not restore {level['id']}")
    return {"id":level["id"], "frames":frames, "click_audits":audits,
            "reset_verified":True, "action_count":len(frames)-1}


def complete_course(reference):
    levels = original_levels()
    domain = load_game(context(6))
    adapter = load_adapter(context(6))
    _, _, protocol, _ = specifications(context(6))
    searches, replays = [], []
    for level in levels:
        protocol.validate(level)
        if errors := domain.validate_level(level):
            raise ValueError(f"{level['id']}: {errors}")
        found = prefix_bfs(domain, level, seed=0, max_expansions=150_000, max_seconds=180)
        if found["status"] != "candidate":
            raise ValueError(f"Search did not finish {level['id']}: {found['reason']}")
        actions = found.pop("actions")
        path = stage(6) / f"{level['id']}.bin"
        write_actions(path, actions, wide=True)
        searches.append(dict(found, id=level["id"], action_count=len(actions), actions_file=path.name,
                             path_sha256=file_hash(path)))
        replays.append(replay(domain, adapter, level, path))
        print(f"{level['id']}: {len(actions)} actions, native WIN and RESET verified", flush=True)
    lengths = [item["action_count"] for item in searches]
    if any(a >= b for a,b in zip(lengths,lengths[1:])):
        raise ValueError(f"Shortest paths do not increase strictly: {lengths}")
    write_json(stage(5) / "course.json", {"title":"Orbit Junction", "levels":levels})
    write_json(stage(6) / "search_results.json", {"levels":searches})
    write_json(stage(7) / "replay_results.json", {"status":"passed", "levels":replays,
               "visual_acceptance":reference, "model_api_calls":0})


if __name__ == "__main__":
    complete_course(qualify_reference())
