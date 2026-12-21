"""Write the 5-by-5 board protocol and independently authored pointer rule cases."""
import os
from pathlib import Path

from pipeline_new.actions import encode_click, write_actions
from pipeline_new.common import write_json

WORK = Path(os.environ["WORK_ROOT"])
GAME = "r11l"


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def array(items, low=0, high=16, **kwargs):
    return {"type": "array", "items": items, "minItems": low, "maxItems": high, **kwargs}


name = {"type": "string", "pattern": "^[a-z][a-z0-9-]*$"}
cell = array(integer(0, 4), 2, 2)
slots = array(integer(0, 15), 3, 3)
group_schema = obj({"key": name, "handles": array(cell, 2, 4, uniqueItems=True),
                    "paintable": {"type": "boolean"}, "paint": slots})
dock_schema = {"oneOf": [obj({"cell": cell, "key": name}),
                         obj({"cell": cell, "colors": array(integer(1, 15), 1, 3, uniqueItems=True)})]}
map_schema = obj({"id": name, "action_limit": integer(1, 60), "strike_limit": integer(1, 5),
                  "groups": array(group_schema, 1, 3), "docks": array(dock_schema, 1, 3),
                  "pigment": array(obj({"cell": cell, "slots": slots})),
                  "walls": array(cell, uniqueItems=True), "hazards": array(cell, uniqueItems=True)})
map_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"


def has(field):
    return {"required": [field]}


def field_condition(field, condition):
    return {"required": [field], "properties": {field: condition}}


bindings = {
    "action_limit": ("Every board has a click counter.", has("action_limit")),
    "select_handle": ("Every group has handle targets.", has("groups")),
    "block_destination": ("A wall blocks its landing cell.", field_condition("walls", {"minItems": 1})),
    "move_handle": ("Every group supplies movable handles.", has("groups")),
    "centroid": ("Every group contains two or more handles.", has("groups")),
    "fixed_dock": ("A keyed dock requires its matching body.", field_condition("docks", {"contains": has("key")})),
    "complete_docks": ("Every map requires a matching dock collection.", has("docks")),
    "apply_pigment": ("A consumable patch is present.", field_condition("pigment", {"minItems": 1})),
    "hazard_recoil": ("A hazard cell is present.", field_condition("hazards", {"minItems": 1})),
    "palette_dock": ("A dock tests a nonempty positive color set.",
                     field_condition("docks", {"contains": has("colors")})),
    "simultaneous_docks": ("At least two docks must remain satisfied together.",
                           field_condition("docks", {"minItems": 2})),
}


def group(handles, *, key="kite", paint=None):
    return {"key": key, "handles": handles, "paintable": paint is not None,
            "paint": [0, 0, 0] if paint is None else paint}


def fixed(cell, key="kite"):
    return {"cell": cell, "key": key}


def palette(cell, colors):
    return {"cell": cell, "colors": colors}


def patch(cell, slots):
    return {"cell": cell, "slots": slots}


def level(identifier, groups, docks, *, pigment=(), walls=(), hazards=(), limit=12, strikes=5):
    return {"id": identifier, "groups": groups, "docks": docks, "pigment": list(pigment),
            "walls": list(walls), "hazards": list(hazards), "action_limit": limit, "strike_limit": strikes}


core = level("two-handle-control", [group([[0, 0], [2, 0]])], [fixed([1, 1])], walls=[[4, 4]])
chroma = level("two-color-contact", [group([[0, 0], [0, 2]], paint=[0, 0, 0])],
               [palette([2, 2], [9, 12])], pigment=[patch([1, 1], [9, 0, 0]), patch([2, 2], [0, 12, 0])])
recoil = level("paint-across-recoil", [group([[0, 0], [0, 2]], paint=[0, 0, 0])], [palette([2, 1], [9])],
               pigment=[patch([1, 1], [9, 0, 0])], hazards=[[1, 1]], strikes=2)
multiple = level("two-live-docks", [group([[0, 0], [2, 0]]), group([[2, 4], [4, 4]], key="beam")],
                 [fixed([1, 1]), fixed([3, 3], "beam")])
clock = ["action_limit"]
select = [*clock, "select_handle"]
blocked = [*clock, "block_destination"]
move = [*clock, "move_handle", "centroid"]
won_fixed = [*move, "fixed_dock", "complete_docks"]
cases = []


def click(x, y):
    return encode_click(8 + 12 * x, 8 + 12 * y)


def expect(state, events=(), status="running", available=None):
    result = {"state": state, "triggered_rules": list(events), "status": status}
    if available is not None:
        result["available_actions"] = available
    return result


def case(identifier, description, rules, actions, expectations, *, kind="trigger", map_id=None, inline=None):
    path = f"rule_paths/{identifier}.bin"
    write_actions(WORK / path, actions, wide=True)
    entry = {"id": identifier, "description": description, "kind": kind, "rule_ids": rules,
             "actions_file": path, "action_count": len(actions), "seed": 0, "expectations": expectations}
    if inline is None:
        entry["map_id"] = map_id or core["id"]
    else:
        entry["level"] = inline
    cases.append(entry)


def body(handles, center, paint=None):
    return {**group(handles, paint=paint), "center": center}


case("snap-and-move-the-mean", "Pixels on either side of a cell boundary snap to different landings.",
     ["move_handle", "centroid", "fixed_dock", "complete_docks"], [encode_click(0, 25), encode_click(1, 26)], [
         expect({"groups": [body([[0, 0], [2, 0]], [1, 0])], "matches": [False]}, available=[6]),
         expect({"groups": [body([[0, 1], [2, 0]], [1, 0])], "matches": [False], "actions_left": 11}, move),
         expect({"groups": [body([[0, 2], [2, 0]], [1, 1])], "matches": [True], "actions_left": 10},
                won_fixed, "won", [])], kind="interaction")
case("select-then-hit-wall", "Selecting another handle leaves positions unchanged. The next click hits a wall.",
     ["select_handle", "block_destination"], [click(2, 0), click(4, 4)], [
         expect({"selected": [0, 0], "actions_left": 12}),
         expect({"selected": [0, 1], "actions_left": 11}, select),
         expect({"selected": [0, 1], "groups": [body([[0, 0], [2, 0]], [1, 0])],
                 "actions_left": 10}, blocked)], kind="interaction")
case("far-edge-snap", "The bottom-right display pixel snaps to the wall in cell four, four.",
     ["block_destination"], [encode_click(63, 63)], [
         expect({"groups": [body([[0, 0], [2, 0]], [1, 0])], "actions_left": 12}),
         expect({"groups": [body([[0, 0], [2, 0]], [1, 0])], "actions_left": 11}, blocked)], kind="boundary")
case("limit-precedes-winning-move", "The last click exhausts the clock before the proposed win.",
     ["action_limit"], [click(0, 2)], [
         expect({"actions_left": 1, "groups": [body([[0, 0], [2, 0]], [1, 0])]}),
         expect({"actions_left": 0, "groups": [body([[0, 0], [2, 0]], [1, 0])]}, clock, "lost", [])],
     inline=level("clock-probe", core["groups"], core["docks"], limit=1))
case("collect-exact-palette", "Two successive landings change different paint slots. The final patch enables the dock.",
     ["apply_pigment", "palette_dock"], [click(2, 0), click(4, 2)], [
         expect({"pigment": chroma["pigment"], "matches": [False]}),
         expect({"pigment": [chroma["pigment"][1]], "matches": [False],
                 "groups": [body([[2, 0], [0, 2]], [1, 1], [9, 0, 0])]}, [*move, "apply_pigment"]),
         expect({"pigment": [], "matches": [True],
                 "groups": [body([[4, 2], [0, 2]], [2, 2], [9, 12, 0])]},
                [*move, "apply_pigment", "palette_dock", "complete_docks"], "won")],
     kind="interaction", map_id=chroma["id"])
case("extra-color-rejected", "The body overlaps the dock, but one extra positive color prevents matching.",
     ["palette_dock"], [click(0, 2)], [
         expect({"matches": [False]}),
         expect({"groups": [body([[0, 2], [2, 0]], [1, 1], [9, 12, 14])], "matches": [False]}, move)],
     kind="non_trigger", inline=level("wrong-palette", [group([[0, 0], [2, 0]], paint=[9, 12, 14])],
                                       [palette([1, 1], [9, 12])]))
case("overwrite-and-deduplicate", "A patch overwrites two positive slots and duplicate colors count once.",
     ["apply_pigment", "palette_dock"], [click(0, 2)], [
         expect({"groups": [body([[0, 0], [2, 0]], [1, 0], [9, 14, 14])], "matches": [False]}),
         expect({"groups": [body([[0, 2], [2, 0]], [1, 1], [9, 12, 12])], "matches": [True]},
                [*move, "apply_pigment", "palette_dock", "complete_docks"], "won")],
     kind="interaction", inline=level("overwrite-patch", [group([[0, 0], [2, 0]], paint=[9, 14, 14])],
                                       [palette([1, 1], [9, 12])], pigment=[patch([1, 1], [0, 12, 12])]))
case("recoil-keeps-paint", "Recoil restores the handles and center while acquired paint survives.",
     ["apply_pigment", "hazard_recoil"], [click(2, 0), click(4, 0)], [
         expect({"groups": [body([[0, 0], [0, 2]], [0, 1], [0, 0, 0])], "strikes": 0}),
         expect({"groups": [body([[0, 0], [0, 2]], [0, 1], [9, 0, 0])], "strikes": 1, "pigment": []},
                [*move, "apply_pigment", "hazard_recoil"]),
         expect({"groups": [body([[4, 0], [0, 2]], [2, 1], [9, 0, 0])], "strikes": 1, "matches": [True]},
                [*move, "palette_dock", "complete_docks"], "won")], kind="interaction", map_id=recoil["id"])
case("strike-threshold", "The last strike ends play at the attempted position before rollback.",
     ["hazard_recoil"], [click(2, 0), click(2, 0)], [
         expect({"strikes": 0, "strike_limit": 2}),
         expect({"strikes": 1, "groups": [body([[0, 0], [0, 2]], [0, 1], [9, 0, 0])]},
                [*move, "apply_pigment", "hazard_recoil"]),
         expect({"strikes": 2, "groups": [body([[2, 0], [0, 2]], [1, 1], [9, 0, 0])]},
                [*move, "hazard_recoil"], "lost", [])], kind="boundary", map_id=recoil["id"])
case("two-docks-remain-matched", "Both matches are live, and a single match is insufficient.",
     ["simultaneous_docks"], [click(0, 2), click(2, 4), click(2, 2)], [
         expect({"dock_count": 2, "matches": [False, False]}),
         expect({"dock_count": 2, "matches": [True, False]}, [*move, "fixed_dock"]),
         expect({"dock_count": 2, "matches": [True, False], "selected": [1, 0]}, select),
         expect({"dock_count": 2, "matches": [True, True]}, won_fixed, "won", [])],
     kind="invariant", map_id=multiple["id"])
case("dock-contact-does-not-latch", "Moving the first body away means the second contact alone cannot win.",
     ["complete_docks"], [click(0, 2), click(0, 0), click(2, 4), click(2, 2)], [
         expect({"matches": [False, False]}),
         expect({"matches": [True, False]}, [*move, "fixed_dock"]),
         expect({"matches": [False, False]}, move),
         expect({"matches": [False, False]}, select),
         expect({"matches": [False, True]}, [*move, "fixed_dock"])], kind="non_trigger", map_id=multiple["id"])

case("recheck-palette-after-recoil", "A later valid move rechecks both docks, including a palette match restored by recoil.",
     ["hazard_recoil", "palette_dock", "fixed_dock"], [click(4, 0), click(2, 0), click(2, 4), click(2, 2)], [
         expect({"matches": [False, False], "strikes": 0}),
         expect({"matches": [False, False], "strikes": 0}, move),
         expect({"matches": [True, False], "strikes": 1, "pigment": []},
                [*move, "apply_pigment", "hazard_recoil"]),
         expect({"matches": [True, False], "selected": [1, 0]}, select),
         expect({"matches": [True, True]}, [*move, "fixed_dock", "palette_dock", "complete_docks"], "won")],
     kind="interaction",
     inline=level("restored-palette", [recoil["groups"][0], multiple["groups"][1]],
                  [recoil["docks"][0], multiple["docks"][1]],
                  pigment=recoil["pigment"], hazards=recoil["hazards"]))

verification = {rule: {"mode": "transition", "rationale": rationale}
                for rule, (rationale, _) in bindings.items()}
verification["simultaneous_docks"] = {
    "mode": "invariant", "rationale": "The concurrent completion test depends on a live collection of dock matches.",
    "state_paths": ["/dock_count", "/matches"],
}
write_json(WORK / "map_protocol.json",
           {"schema_version": "pipeline-new/map-protocol/v1", "game_id": GAME,
            "description": "A 5-by-5 board uses ordered groups of two to four handles. Each body is centered at the integer-floor mean. Docks are keyed or use a nonempty color set. Paint patches contain three ordered overwrite slots.",
            "map_schema": map_schema,
            "rule_bindings": {key: {"description": desc, "exposure_schema": schema}
                              for key, (desc, schema) in bindings.items()},
            "variant_fields": ["/groups", "/docks", "/pigment", "/walls", "/hazards"],
            "unordered_fields": ["/walls", "/hazards"]})
write_json(WORK / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1",
                                        "game_id": GAME, "maps": [core, chroma, recoil, multiple]})
write_json(WORK / "rule_cases.json",
           {"schema_version": "pipeline-new/rule-cases/v2", "cases": cases, "verification": verification,
            "assumptions": [
                "All 64-by-64 pointer coordinates snap to the visible 5-by-5 grid. The two-pixel outer border snaps to the nearest edge cell.",
                "A click on an occupied handle cell changes selection, otherwise it requests a placement. A wall rejects the destination only.",
                "Pixel-mask contact is abstracted as exact cell contact. The two independent centroid coordinates are floored.",
                "Paint is stored in three slots. A zero patch slot leaves existing paint intact. Earlier group order breaks simultaneous contact ties.",
                "The per-level action and strike thresholds are configurable within source upper bounds.",
                "Recoil resolves in one action, retaining paint and consuming the patch. At the strike limit no positional rollback occurs.",
                "Only permitted relocation can finish a level.",
                "Each permitted relocation checks all current matches, including a match restored by an earlier recoil.",
            ]})

