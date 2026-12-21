"""Author the pilot's scope, schema, and independent rule expectations."""
from copy import deepcopy
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import read_json, write_json

ROOT = Path(__file__).resolve().parent
RULES = {
    "click_cost": ("Every native click costs one unit and may exhaust the action budget.", "Any click.", ["Decrease the available count."], []),
    "select": ("Clicking a control handle selects that handle.", "The input lands on an occupied handle.", ["Set the active group and handle."], ["click_cost"]),
    "blocked": ("A landing outside the permitted surface leaves all handles fixed.", "The input misses handles and its destination is unavailable.", ["Keep the current positions."], ["click_cost"]),
    "place": ("A valid landing moves the selected handle.", "No handle occupies the chosen permitted destination.", ["Move the active handle to the requested position."], ["select", "blocked"]),
    "centroid": ("A body follows the integer floor of the mean of its group of handles.", "A handle changes position.", ["Recompute both centroid coordinates."], ["place"]),
    "align_circuits": ("Complete when all bodies satisfy their required positions simultaneously.", "After a permitted placement, all targets match.", ["Win the level."], ["centroid"]),
}


def author_source_scope():
    source = ROOT / "stage1"
    kinds = {
        kind: read_json(source / f"{kind}_rules.json")["rules"]
        for kind in ["core", "additional"]
    }
    write_json(source / "source_rule_archive.json", {"game_id": "r11l", **kinds})
    rules = []
    for index, (key, (description, condition, effects, dependencies)) in enumerate(RULES.items()):
        rules.append({"id": key, "description": description, "condition": condition,
                      "state_changes": effects, "execution_order": index, "dependencies": dependencies,
                      "boundary_cases": ["No later placement is applied once the click budget expires."],
                      "status": "supported", "scope": "logic", "reachable": True})
    presentation = [row for row in kinds["additional"] if row["scope"] == "presentation"]
    for kind, rows in [("core", rules), ("additional", presentation)]:
        write_json(source / f"{kind}_rules.json",
                   {"schema_version": "pipeline-new/rules/v1", "game_id": "r11l", "kind": kind, "rules": rows})
    maps = read_json(source / "maps.json")
    translates = {
        "action_limit": "click_cost", "select_handle": "select", "block_destination": "blocked",
        "move_handle": "place", "centroid": "centroid", "fixed_dock": "align_circuits",
        "complete_docks": "align_circuits", "simultaneous_docks": "align_circuits",
        "readable_links": "readable_links", "feedback_and_meter": "feedback_and_meter",
    }
    for row in maps["maps"]:
        for item in [row, *row["entities"]]:
            item["rule_ids"] = sorted({translates[k] for k in item["rule_ids"] if k in translates})
    write_json(source / "maps.json", maps)


def object_schema(fields, optional=()):
    return {"type": "object", "properties": fields, "required": [field for field in fields if field not in optional],
            "additionalProperties": False}


def number(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def sequence(items, low=0, high=4096, **kwargs):
    return {"type": "array", "items": items, "minItems": low, "maxItems": high, **kwargs}


def author_schema_and_cases(level):
    work = ROOT / "stage2"
    coord = sequence(number(0, 63), 2, 2)
    palette = number(0, 15)
    index = number(0, 4095)
    name = {"type": "string", "minLength": 1}
    sprite = object_schema({
        "pixels": sequence(sequence(number(-2, 15), 1, 128), 1, 128),
        "x": number(-128, 128), "y": number(-128, 128), "layer": number(-128, 128),
        "visible": {"type": "boolean"}, "rotation": number(-360, 360), "scale": number(-64, 64),
        "mirror_lr": {"type": "boolean"}, "mirror_ud": {"type": "boolean"},
        "name": name, "tags": sequence(name),
    }, optional={"rotation", "scale", "mirror_lr", "mirror_ud", "name", "tags"})
    scene = object_schema({
        "camera": object_schema({"x": number(-64, 64), "y": number(-64, 64), "width": {"const": 64},
                                 "height": {"const": 64}, "background": palette, "letter_box": palette}),
        "instances": sequence(sprite, 3),
    })
    binding = object_schema({"body": index, "dock": index, "handles": sequence(index, 2, 4),
                             "handle_color": palette, "selected_color": palette,
                             "dock_color": palette, "matched_color": palette})
    scene_style = object_schema({
        "scene": scene, "bindings": sequence(binding, 1, 4),
        "links": object_schema({"color": palette, "backgrounds": sequence(palette, 1, 16)}),
        "meter": object_schema({"background": palette, "fill": palette}),
        "signal": object_schema({"rect": sequence(number(0, 63), 3, 3),
                                 "colors": object_schema({"won": palette, "lost": palette})}),
    }, optional={"signal"})
    group = object_schema({"key": name, "handles": sequence(coord, 2, 4), "target": coord})
    schema = object_schema({"id": name, "snap": {"type": "boolean"}, "action_limit": number(2, 60),
                            "anchors": sequence(coord, 1, 4096, uniqueItems=True),
                            "groups": sequence(group, 1, 4),
                            "selected": sequence(number(0, 3), 2, 2), "visual": scene_style}, optional={"selected"})
    fields = {"click_cost": "action_limit", "select": "groups", "blocked": "anchors",
              "place": "anchors", "centroid": "groups", "align_circuits": "groups"}
    bindings = {key: {"description": description, "exposure_schema": {"required": [fields[key]]}}
                for key, (description, *_rest) in RULES.items()}
    write_json(work / "map_protocol.json",
               {"schema_version": "pipeline-new/map-protocol/v1", "game_id": "r11l",
                "description": "Centroid groups, permitted 64-by-64 landing placements, and typed shared visual bindings.",
                "map_schema": schema, "rule_bindings": bindings, "variant_fields": ["/anchors", "/groups"],
                "unordered_fields": ["/anchors"]})
    write_json(work / "example_maps.json",
               {"schema_version": "pipeline-new/example-maps/v1", "game_id": "r11l", "maps": [level]})

    def groups(cyan_first, cyan_second, cyan_center, amber_first, amber_center):
        return [{"key": "cyan", "handles": [cyan_first, cyan_second], "body": cyan_center, "target": [38, 26]},
                {"key": "amber", "handles": [amber_first, [56, 8], [44, 44]], "body": amber_center,
                 "target": [48, 36]}]

    def step(clocks, selected, positions, events=(), status="running"):
        return {"state": {"clicks_left": clocks, "selected": selected, "groups": positions},
                "status": status, "triggered_rules": list(events),
                "available_actions": [6] if status == "running" else []}

    initial = groups([8, 8], [8, 32], [8, 20], [32, 8], [44, 20])
    moved = groups([20, 20], [8, 32], [14, 26], [32, 8], [44, 20])
    cyan_fit = groups([20, 20], [56, 32], [38, 26], [32, 8], [44, 20])
    both_fit = groups([20, 20], [56, 32], [38, 26], [44, 56], [48, 36])
    move = ("click_cost", "place", "centroid")
    select = ("click_cost", "select")
    blocked = ("click_cost", "blocked")
    cases = []

    def case(key, description, required, clicks, expected, *, kind, inline=None):
        file = f"rule_paths/{key}.bin"
        write_actions(work / file, [encode_click(x, y) for x, y in clicks], wide=True)
        record = {"id": key, "description": description, "kind": kind, "rule_ids": required,
                  "actions_file": file, "action_count": len(clicks), "expectations": expected, "seed": 0}
        if inline is None:
            record["map_id"] = level["id"]
        else:
            record["level"] = inline
        cases.append(record)

    case("align-both-circuits", "Select and move three anchors from two groups to reach both docks.",
         ["select", "place", "centroid", "align_circuits"],
         [(19, 19), (8, 32), (56, 32), (32, 8), (44, 56)],
         [step(18, [0, 0], initial), step(17, [0, 0], moved, move),
          step(16, [0, 1], moved, select), step(15, [0, 1], cyan_fit, move),
          step(14, [1, 0], cyan_fit, select), step(13, [1, 0], both_fit, (*move, "align_circuits"), "won")],
         kind="interaction")
    case("invalid-surface", "Clicking the corner of an unavailable snapped cell costs a turn but leaves the body fixed.",
         ["blocked"], [(0, 47)], [step(18, [0, 0], initial), step(17, [0, 0], initial, blocked)], kind="trigger")
    short = {**deepcopy(level), "id": "clock-probe", "action_limit": 2}
    case("clock-exhaustion", "The last click reaches the cap before a legal movement is applied.",
         ["click_cost"], [(0, 47), (19, 19)],
         [step(2, [0, 0], initial), step(1, [0, 0], initial, blocked),
          step(0, [0, 0], initial, ("click_cost",), "lost")], kind="trigger", inline=short)
    write_json(work / "rule_cases.json", {"schema_version": "pipeline-new/rule-cases/v2",
               "verification": {key: {"mode": "transition", "rationale": "The rule executes during a click."} for key in RULES},
               "assumptions": ["The public puzzle uses exact center matching and snapped posts. The source visual test uses raw coordinates and is scoped to diagnostic movement."],
               "cases": cases})

