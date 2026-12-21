"""Extract r11l rules and mechanically preserve reference records."""
import os
from pathlib import Path

from pipeline_new.common import load_module, read_json, write_json
from pipeline_new.visual_assets import PALETTE

CORE = [
    ("action_limit", "Every click consumes one action. At count 60, lose before processing the click.",
     "At the beginning of a non-reset action.", ["Increment the counter; lose at the threshold."], [],
     "Selection, invalid placements and clicks outside the board count. Level initialization resets the counter."),
    ("select_handle", "Clicking a handle selects it, with one selected at a time.",
     "A click hits the bounding box of a handle.", ["Use that handle for later placements."], [],
     "Initialize to the nearest handle to the top-left origin using squared distance. Overlapping hitboxes use the first match."),
    ("block_destination", "A barrier blocks only the requested handle landing.",
     "An in-bounds click selects no handle and the proposed handle footprint collides with terrain.",
     ["Keep the handle at its former position."], ["select_handle"],
     "No swept-path test occurs. Out-of-grid clicks also leave the handle unchanged."),
    ("move_handle", "A click that selects no handle moves the selected handle to center on the click.",
     "The selected handle's requested landing is in the camera grid and does not hit a barrier.",
     ["Set the handle's top-left to the click minus its half size."], ["select_handle", "block_destination"],
     "The interpolation uses one resolved movement step."),
    ("centroid", "A body's center follows the floor of the mean of its own handle centers.",
     "At initialization with at least two handles and whenever a member of that group moves.",
     ["Recompute the center of the affected body."], ["move_handle"],
     "Recoil recalculates the same mean from restored coordinates. Unrelated groups do not move."),
    ("fixed_dock", "A keyed dock requires collision by its own same-key body.",
     "After a permitted relocation, the body keyed to a required dock overlaps it.",
     ["Satisfy that dock while contact lasts."], ["centroid"],
     "Decorative socket keys are excluded. Collision uses the configured sprite masks or bounds."),
    ("complete_docks", "A non-rejected relocation wins the level when every required dock is satisfied.",
     "After permitted placement, paint and hazard resolution, all required docks match.",
     ["Advance after contact feedback, or win on the final level."], ["centroid"],
     "Selection clicks do not check completion. Decorative sockets are exempt."),
]

EXTRA = [
    ("apply_pigment", "A paintable body consumes overlapping pigment, copying positive patch pixels at corresponding offsets.",
     "After updating the body center, a paintable body overlaps an unconsumed pigment patch.",
     ["Replace the positive patch pixels in the body.", "Remove consumed pigment."], ["centroid"],
     "Zero and negative patch pixels do not write. Later paint can overwrite colors. Paint edits survive recoil."),
    ("hazard_recoil", "Any body touching hazard terrain vetoes the placement and incurs one strike.",
     "After applying pigment, at least one body collides with hazard terrain.",
     ["Increment strikes once.", "On strike five lose; otherwise restore the moved handle and centroid."], ["centroid"],
     "The hazard check takes precedence over matching goals. Previously applied pigment and consumption persist."),
    ("palette_dock", "An unkeyed dock accepts an overlapping paintable body with the exact same nonempty positive-color set.",
     "A required dock has no keyed body and a paintable body overlaps it after color updates.",
     ["Count that dock as satisfied only on exact palette match."], ["apply_pigment"],
     "Duplicates and pixel placement do not affect set equality. Extra or missing colors invalidate the match."),
    ("simultaneous_docks", "Multiple required docks must be satisfied concurrently.",
     "At least two required docks appear in the level.",
     ["Check the whole collection before advancing."], ["complete_docks"],
     "Leaving a dock invalidates earlier contact."),
    ("readable_links", "The source distinguishes handles, bodies, receptacles, and terrain and draws their connections.",
     "Render the level after initialization and input.",
     ["Highlight the selected handle and draw links to the body center."], [],
     "Selection uses a 0/3 outline remap. Gray links draw over empty area only. Some colored sockets are decorative."),
    ("feedback_and_meter", "The source signals contact and remaining actions.",
     "Render the action meter and any current contact animation.",
     ["Draw the remaining action fraction in display column zero.", "Flash white target or hazard feedback."], [],
     "The five flash cycles are presentation timing. Correct-dock overlays persist while contact is maintained."),
]

ROLE_RULES = {
    "handle": ["select_handle", "move_handle", "centroid"],
    "body": ["centroid"],
    "paintable_body": ["centroid", "apply_pigment"],
    "fixed_dock": ["fixed_dock"],
    "palette_dock": ["palette_dock"],
    "wall": ["block_destination"],
    "hazard": ["hazard_recoil"],
    "pigment": ["apply_pigment"],
    "decorative_dock": ["readable_links"],
    "decoration": ["readable_links"],
    "dock_feedback": ["feedback_and_meter"],
    "hazard_feedback": ["feedback_and_meter"],
}

USAGE = {
    "handle": "Selectable handle. Connected to its moving body. Selection changes the 0/3 border.",
    "body": "Fixed-key body, centered at the integer mean of its own handles.",
    "paintable_body": "Body whose positive pixels can change through consuming patches.",
    "fixed_dock": "Required contact marker for a matching keyed body.",
    "palette_dock": "Required contact marker for a paintable body with the same positive color set.",
    "wall": "Irregular terrain mask checked only on handle destinations.",
    "hazard": "Terrain mask checked against body positions after painting.",
    "pigment": "A consumable patch that overwrites positive-index body pixels.",
    "decorative_dock": "Colored socket instance exempt from the goal check.",
    "decoration": "Static accent with no completion effect.",
    "dock_feedback": "White overlay used during and after correct dock contact.",
    "hazard_feedback": "White flash on a rejected body position before recoil.",
}


def classify(name, keys):
    if name.startswith("roefwulewcui-"):
        return "handle"
    if name.startswith("roefwu-whkxtx"):
        return "paintable_body"
    if name.startswith("roefwu-"):
        return "body"
    if name.startswith("flkdtg-dirwzt"):
        return "decorative_dock"
    if name.startswith("flkdtg-"):
        return "fixed_dock" if name.removeprefix("flkdtg-") in keys else "palette_dock"
    if name.startswith("wakneh-"):
        return "wall"
    if name.startswith("defgjl-"):
        return "hazard"
    if name.startswith("puukul-"):
        return "pigment"
    if name == "flvobx-flkdtg":
        return "dock_feedback"
    if name == "flvobx-roefwu":
        return "hazard_feedback"
    return "decoration"


def extract_maps(module):
    maps = []
    uses = {}
    for index, level in enumerate(module.levels, 1):
        level_id = f"original-{index:02}"
        width, height = level.grid_size
        sprites = level.get_sprites()
        keys = {s.name.removeprefix("roefwu-") for s in sprites if s.name.startswith("roefwu-")}
        entities = []
        for i, s in enumerate(sprites, 1):
            role = classify(s.name, keys)
            uses.setdefault(s.name, {}).setdefault(role, set()).add(level_id)
            props = {
                "asset_id": s.name, "raw_origin": [s.x, s.y], "rotation": s.rotation,
                "mirror_lr": s._mirror_lr, "mirror_ud": s._mirror_ud, "layer": s._layer,
                "scale": s._scale, "blocking": s._blocking.name, "interaction": s._interaction.name,
                "tags": list(s._tags),
            }
            if not (s.pixels == module.sprites[s.name].pixels).all():
                props["instance_palette_indices"] = s.pixels.tolist()
            entities.append({"id": f"{role}-{i}", "type": role,
                             "position": [max(0, min(s.x, width - 1)), max(0, min(s.y, height - 1))],
                             "properties": props, "rule_ids": ROLE_RULES[role]})
        handles = [e for e in entities if e["type"] == "handle"]
        selected = min(handles, key=lambda e: sum(x ** 2 for x in e["properties"]["raw_origin"]))
        goals = [{"dock_id": e["id"], "mode": e["type"]} for e in entities
                 if e["type"] in {"fixed_dock", "palette_dock"}]
        rule_ids = {rule for e in entities for rule in e["rule_ids"]}
        rule_ids.update(("action_limit", "complete_docks", "readable_links", "feedback_and_meter"))
        if len(goals) > 1:
            rule_ids.add("simultaneous_docks")
        maps.append({"id": level_id, "width": width, "height": height, "entities": entities,
                     "initial": {"selected_handle": selected["id"], "max_actions": 60, "hazard_limit": 5},
                     "goals": goals, "rule_ids": sorted(rule_ids),
                     "data": {"level_number": index, "level_parameters": level._data,
                              "position_note": "Entity anchors are clipped for indexing. raw_origin preserves source origins."}})
    for name in ("flvobx-flkdtg", "flvobx-roefwu"):
        uses[name] = {classify(name, set()): set()}
    return maps, uses


def main():
    source_file = Path(os.environ["SOURCE_ROOT"]) / "r11l.py"
    work = Path(os.environ["WORK_ROOT"])
    module = load_module(source_file)
    maps, uses = extract_maps(module)
    execution = ["action_limit", "select_handle", "block_destination", "move_handle", "centroid",
                 "apply_pigment", "hazard_recoil", "fixed_dock", "palette_dock", "complete_docks",
                 "simultaneous_docks", "readable_links", "feedback_and_meter"]
    for kind, rows in (("core", CORE), ("additional", EXTRA)):
        rules = []
        for key, desc, condition, changes, dependencies, edges in rows:
            rules.append({"id": key, "description": desc, "condition": condition, "state_changes": changes,
                          "execution_order": execution.index(key), "dependencies": dependencies, "boundary_cases": [edges],
                          "scope": "presentation" if key in execution[-2:] else "logic", "status": "supported",
                          "reachable": True, "exposure_entity_types": [role for role, ids in ROLE_RULES.items() if key in ids]})
        write_json(work / f"{kind}_rules.json", {"schema_version": "pipeline-new/rules/v1",
                                               "game_id": "r11l", "kind": kind, "rules": rules})
    assets = {name: {"description": " / ".join(sorted(by_role)), "roles": sorted(by_role),
                     "usage": " ".join(USAGE[role] for role in sorted(by_role)),
                     "pixels": module.sprites[name].pixels.tolist(),
                     "applicable_maps": sorted(set().union(*by_role.values())),
                     "metadata": {"source_sprite_name": name}}
              for name, by_role in uses.items()}
    bindings = [{"role": role, "asset_ids": [name for name, record in assets.items() if role in record["roles"]],
                 "usage": description} for role, description in USAGE.items()]
    write_json(work / "maps.json", {"schema_version": "pipeline-new/maps/v1", "game_id": "r11l",
                                    "maps": maps, "entity_types": {role: {"description": usage} for role, usage in USAGE.items()},
                                    "assets": {"registry": "visual_assets.json"}})
    write_json(work / "visual_assets.json",
               {"schema_version": "pipeline-new/visual-assets/v1", "game_id": "r11l", "palette": PALETTE,
                "summary": "Linked handles control moving bodies. Early docks are keyed to a body; later docks use exact paint sets. Terrain and feedback overlays have separate visual roles.",
                "assets": assets, "bindings": [binding for binding in bindings if binding["asset_ids"]],
                "notes": ["Source assets are archived under the accompanying MIT notice.",
                          "The step meter and thin empty-space group lines are drawn procedurally."]})
    stored = read_json(work / "visual_assets.json")["assets"]
    for name, record in stored.items():
        pixels = module.sprites[name].pixels
        assert (len(record["pixels"]), len(record["pixels"][0])) == pixels.shape
        assert record["pixels"] == pixels.tolist()
    write_json(work / "asset_audit.json", {"status": "passed", "asset_matrices": len(stored), "original_maps": len(maps)})
    license_lines = [line.removeprefix("#").lstrip() for line in source_file.read_text().splitlines()[:21]]
    (work / "SOURCE_LICENSE.txt").write_text("\n".join(license_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


