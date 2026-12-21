"""Write the standalone logical protocol and independently authored rule examples."""
from pathlib import Path
import os

from pipeline_new.actions import write_actions
from pipeline_new.common import write_json

WORK = Path(os.environ["WORK_ROOT"])
GAME = "r11l"


def obj(properties, required=None):
    return {"type": "object", "properties": properties, "additionalProperties": False,
            "required": list(properties) if required is None else required}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def array(items, low=0, high=12, **kw):
    return {"type": "array", "items": items, "minItems": low, "maxItems": high, **kw}


name = {"type": "string", "pattern": "^[a-z][a-z0-9-]*$"}
column = integer(0, 7)
rail = integer(0, 2)
slots = array(integer(0, 15), 3, 3)
cell = {"type": "array", "prefixItems": [rail, column], "items": False, "minItems": 2, "maxItems": 2}
group_schema = obj({"key": name, "row": rail, "handles": array(column, 2, 4),
                    "paintable": {"type": "boolean"}, "paint": slots})
dock_schema = {"oneOf": [obj({"row": rail, "x": column, "key": name}),
                         obj({"row": rail, "x": column, "colors": array(integer(1, 15), 1, 3, uniqueItems=True)})]}
map_schema = obj({"id": name, "width": integer(3, 8), "action_limit": integer(1, 60),
                  "strike_limit": integer(1, 5), "groups": array(group_schema, 1, 3),
                  "docks": array(dock_schema, 1, 3), "pigment": array(obj({"row": rail, "x": column, "slots": slots})),
                  "walls": array(cell, uniqueItems=True), "hazards": array(cell, uniqueItems=True)})
map_schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"


def has(field):
    return {"required": [field]}


def field_condition(field, condition):
    return {"required": [field], "properties": {field: condition}}


bindings = {
    "action_limit": ("Every map has a finite action counter.", has("action_limit")),
    "select_handle": ("Every rail puzzle gives access to its handle cycle.", has("groups")),
    "block_destination": ("Every rail has hard end boundaries. A wall may block an interior column.", has("width")),
    "move_handle": ("At least one group supplies movable handles.", has("groups")),
    "centroid": ("The group specification contains two or more handles.", has("groups")),
    "fixed_dock": ("A keyed dock requires its matching group.", field_condition("docks", {"contains": has("key")})),
    "complete_docks": ("Every map requires a set of dock matches.", has("docks")),
    "apply_pigment": ("At least one consumable pigment patch is present.", field_condition("pigment", {"minItems": 1})),
    "hazard_recoil": ("At least one body-contact hazard is present.", field_condition("hazards", {"minItems": 1})),
    "palette_dock": ("At least one unkeyed dock specifies its exact positive colors.",
                     field_condition("docks", {"contains": has("colors")})),
    "simultaneous_docks": ("At least two docks have to remain satisfied together.", field_condition("docks", {"minItems": 2})),
}


def group(handles, *, key="kite", row=0, paint=None):
    return {"key": key, "row": row, "handles": handles,
            "paintable": paint is not None, "paint": [0, 0, 0] if paint is None else paint}


def fixed(x, *, key="kite", row=0):
    return {"row": row, "x": x, "key": key}


def palette(x, colors, row=0):
    return {"row": row, "x": x, "colors": colors}


def patch(x, values, row=0):
    return {"row": row, "x": x, "slots": values}


def level(identifier, groups, docks, *, pigment=(), walls=(), hazards=(), width=6, limit=12, strikes=5):
    return {"id": identifier, "width": width, "groups": groups, "docks": docks,
            "pigment": list(pigment), "walls": list(walls), "hazards": list(hazards),
            "action_limit": limit, "strike_limit": strikes}


core = level("split-handles", [group([0, 2])], [fixed(2)], walls=[[0, 3]])
chroma = level("two-pigments", [group([0, 2], paint=[0, 0, 0])], [palette(3, [9, 12])],
               pigment=[patch(2, [9, 0, 0]), patch(3, [0, 12, 0])])
recoil = level("recoil-transfer", [group([2, 1], paint=[0, 0, 0])], [palette(0, [9])],
               pigment=[patch(2, [9, 0, 0])], hazards=[[0, 2]], strikes=2)
multiple = level("parallel-rails", [group([1, 2]), group([1, 2], key="beam", row=1)],
                 [fixed(2), fixed(2, key="beam", row=1)])

move = ["action_limit", "move_handle", "centroid"]
clock = ["action_limit"]
select = [*clock, "select_handle"]
blocked = [*clock, "block_destination"]
won_fixed = [*move, "fixed_dock", "complete_docks"]
cases = []


def expect(state, events=(), status="running", available=None):
    result = {"state": state, "triggered_rules": list(events), "status": status}
    if available is not None:
        result["available_actions"] = available
    return result


def case(identifier, description, rules, actions, expectations, *, kind="trigger", map_id=None, inline=None):
    path = f"rule_paths/{identifier}.bin"
    write_actions(WORK / path, actions)
    entry = {"id": identifier, "description": description, "kind": kind, "rule_ids": rules,
             "actions_file": path, "action_count": len(actions), "seed": 0,
             "expectations": expectations}
    if inline is None:
        entry["map_id"] = map_id or core["id"]
    else:
        entry["level"] = inline
    cases.append(entry)


def group_state(handles, center, key="kite", paintable=False, paint=None, row=0):
    return {"key": key, "row": row, "handles": handles, "center": center,
            "paintable": paintable, "paint": [0, 0, 0] if paint is None else paint}


case("basic-centroid-and-win", "Two right steps move the mean from 1 to 2 and align the keyed dock.",
     ["move_handle", "centroid", "fixed_dock", "complete_docks"], [4, 4], [
         expect({"groups": [group_state([0, 2], 1)], "matches": [False]}, available=[3, 4, 5]),
         expect({"groups": [group_state([1, 2], 1)], "matches": [False], "actions_left": 11}, move),
         expect({"groups": [group_state([2, 2], 2)], "matches": [True], "actions_left": 10},
                won_fixed, "won", [])],
     kind="interaction")
case("select-and-wall", "Selection changes the command target; the selected right handle cannot land on the wall.",
     ["select_handle", "block_destination"], [5, 4], [
         expect({"selected": [0, 0], "actions_left": 12}),
         expect({"selected": [0, 1], "actions_left": 11}, select),
         expect({"selected": [0, 1], "groups": [group_state([0, 2], 1)], "actions_left": 10}, blocked)],
     kind="interaction")
case("left-boundary", "Left from column zero charges a turn and leaves the selected handle in place.",
     ["block_destination"], [3], [
         expect({"groups": [group_state([0, 2], 1)], "actions_left": 12}),
         expect({"groups": [group_state([0, 2], 1)], "actions_left": 11}, blocked)], kind="boundary")
case("clock-expires-before-movement", "The final command loses before it can enter the winning coordinate.",
     ["action_limit"], [4], [
         expect({"actions_left": 1, "groups": [group_state([1, 2], 1)]}),
         expect({"actions_left": 0, "groups": [group_state([1, 2], 1)]}, clock, "lost", [])],
     inline=level("clock-probe", [group([1, 2])], [fixed(2)], limit=1))
case("collect-exact-palette", "Two slots gain separate colors. The second patch and the dock resolve in the same move.",
     ["apply_pigment", "palette_dock"], [4, 4, 4, 4], [
         expect({"pigment": chroma["pigment"], "matches": [False]}),
         expect({"groups": [group_state([1, 2], 1, paintable=True)], "matches": [False]}, move),
         expect({"pigment": [chroma["pigment"][1]],
                 "groups": [group_state([2, 2], 2, paintable=True, paint=[9, 0, 0])]}, [*move, "apply_pigment"]),
         expect({"groups": [group_state([3, 2], 2, paintable=True, paint=[9, 0, 0])]}, move),
         expect({"pigment": [], "matches": [True],
                 "groups": [group_state([4, 2], 3, paintable=True, paint=[9, 12, 0])]},
                [*move, "apply_pigment", "palette_dock", "complete_docks"], "won")],
     kind="interaction", map_id=chroma["id"])
case("wrong-extra-color", "A dock rejects a body that has both required colors and one extra color.",
     ["palette_dock"], [4], [
         expect({"matches": [False]}),
         expect({"groups": [group_state([2, 2], 2, paintable=True, paint=[9, 12, 14])],
                 "matches": [False]}, move)],
     kind="non_trigger", inline=level("wrong-palette", [group([1, 2], paint=[9, 12, 14])], [palette(2, [9, 12])]))
case("paint-overwrites-and-duplicates-collapse", "A patch replaces both conflicting slots. Repeated colors count once.",
     ["apply_pigment", "palette_dock"], [4], [
         expect({"groups": [group_state([1, 2], 1, paintable=True, paint=[9, 14, 14])], "matches": [False]}),
         expect({"groups": [group_state([2, 2], 2, paintable=True, paint=[9, 12, 12])], "matches": [True]},
                [*move, "apply_pigment", "palette_dock", "complete_docks"], "won")],
     kind="interaction",
     inline=level("overwrite-slots", [group([1, 2], paint=[9, 14, 14])], [palette(2, [9, 12])],
                  pigment=[patch(2, [0, 12, 12])]))
case("recoil-keeps-paint", "The hazard restores the handle and center while retaining the acquired color.",
     ["apply_pigment", "hazard_recoil"], [4, 3, 3], [
         expect({"groups": [group_state([2, 1], 1, paintable=True)], "strikes": 0}),
         expect({"groups": [group_state([2, 1], 1, paintable=True, paint=[9, 0, 0])], "strikes": 1, "pigment": []},
                [*move, "apply_pigment", "hazard_recoil"]),
         expect({"groups": [group_state([1, 1], 1, paintable=True, paint=[9, 0, 0])], "strikes": 1}, move),
         expect({"groups": [group_state([0, 1], 0, paintable=True, paint=[9, 0, 0])], "strikes": 1, "matches": [True]},
                [*move, "palette_dock", "complete_docks"], "won")],
     kind="interaction", map_id=recoil["id"])
case("strike-threshold", "The strike cap ends play at the attempted position before repair or goal checking.",
     ["hazard_recoil"], [4, 4], [
         expect({"strikes": 0, "strike_limit": 2}),
         expect({"strikes": 1, "groups": [group_state([2, 1], 1, paintable=True, paint=[9, 0, 0])]},
                [*move, "apply_pigment", "hazard_recoil"]),
         expect({"strikes": 2, "groups": [group_state([3, 1], 2, paintable=True, paint=[9, 0, 0])]},
                [*move, "hazard_recoil"], "lost", [])],
     kind="boundary", map_id=recoil["id"])
case("simultaneous-matches", "One match leaves play active. Both are required at the same time.",
     ["simultaneous_docks"], [4, 5, 5, 4], [
         expect({"dock_count": 2, "matches": [False, False]}),
         expect({"dock_count": 2, "matches": [True, False]}, [*move, "fixed_dock"]),
         expect({"dock_count": 2, "matches": [True, False], "selected": [0, 1]}, select),
         expect({"dock_count": 2, "matches": [True, False], "selected": [1, 0]}, select),
         expect({"dock_count": 2, "matches": [True, True]}, won_fixed, "won", [])],
     kind="invariant", map_id=multiple["id"])
case("dock-matches-do-not-latch", "The first body loses the match upon leaving. The second alone does not win.",
     ["complete_docks"], [4, 3, 5, 5, 4], [
         expect({"matches": [False, False]}),
         expect({"matches": [True, False]}, [*move, "fixed_dock"]),
         expect({"matches": [False, False]}, move),
         expect({"matches": [False, False]}, select),
         expect({"matches": [False, False]}, select),
         expect({"matches": [False, True]}, [*move, "fixed_dock"])],
     kind="non_trigger", map_id=multiple["id"])

verification = {rule: {"mode": "transition", "rationale": rationale}
                for rule, (rationale, _) in bindings.items()}
verification["simultaneous_docks"] = {
    "mode": "invariant", "rationale": "Concurrent completion is a structural condition on one live dock collection.",
    "state_paths": ["/dock_count", "/matches"],
}
write_json(WORK / "map_protocol.json",
           {"schema_version": "pipeline-new/map-protocol/v1", "game_id": GAME,
            "description": "Each group owns a horizontal rail and controls its floor-mean body with ordered handles. Each dock is keyed or tests a nonempty palette set. Pigment is three ordered slot overwrites.",
            "map_schema": map_schema,
            "rule_bindings": {key: {"description": description, "exposure_schema": schema}
                              for key, (description, schema) in bindings.items()},
            "variant_fields": ["/width", "/groups", "/docks", "/pigment", "/walls", "/hazards"],
            "unordered_fields": ["/walls", "/hazards"]})
write_json(WORK / "example_maps.json", {"schema_version": "pipeline-new/example-maps/v1", "game_id": GAME,
                                        "maps": [core, chroma, recoil, multiple]})
write_json(WORK / "rule_cases.json",
           {"schema_version": "pipeline-new/rule-cases/v2", "cases": cases,
            "verification": verification,
            "assumptions": ["Discrete commands 3 and 4 move the selected rail handle one column. Command 5 cycles the selection in stored group and handle order.",
                            "Source sprite overlaps are abstracted as exact cell contact. One group owns each rail. Distinct handles can share a column because tracks for each handle are drawn separately.",
                            "Paint is a three-slot representation of the source pixel overlays. A zero patch slot leaves existing paint unchanged.",
                            "The per-level action and strike thresholds are map parameters. Their upper bounds match the source caps.",
                            "Recoil is atomic at the end of a single action, retaining paint and consumed patches. At the strike threshold no rollback occurs.",
                            "Only allowed movement resolves completion. Every accepted example starts with an unsatisfied dock."]})


