"""Extract inert source map records, selected art, and authored gameplay rules."""
from collections import defaultdict
from pathlib import Path
import sys

from pipeline_new.common import load_module, write_json
from pipeline_new.visual_assets import PALETTE

ROOT = Path(__file__).resolve().parent
GAME_ID = "vc33"
ROLES = {
    "0001symqacyexa": "reserve_floor",
    "0004sttgkofqwb": "bridge",
    "0010gnulkywfpz": "target",
    "0016uciqlhjlom": "token",
    "0022jvmlspyigc": "transfer",
    "0025yfyiswdvoh": "wall",
    "0043nzrtobajqi": "column",
}
ROLE_RULES = {
    "reserve_floor": ["transfer_bounds"],
    "bridge": ["swap_tokens"],
    "target": ["match_goals"],
    "token": ["transfer_volume", "match_goals"],
    "transfer": ["select_control", "transfer_volume"],
    "wall": ["match_goals", "transfer_bounds"],
    "column": ["transfer_volume", "transfer_bounds"],
}

def rule(key, description, condition, changes, order, parents, bounds, roles=(), scope="logic"):
    return dict(id=key, description=description, condition=condition, state_changes=changes,
                execution_order=order, dependencies=parents, boundary_cases=bounds,
                status="supported", scope=scope, reachable=True, exposure_entity_types=list(roles))

CORE = [
    rule("select_control", "Use ACTION6 with screen x and y coordinates. The sprite hit at those coordinates may select a transfer or bridge control.",
         "An ordinary user action is accepted in a running room.",
         ["Resolve the clicked control and its associated columns when the visible control is hit."], 0, [],
         ["A click on empty space or a non-control does not move any object in the source."], ["transfer", "bridge"]),
    rule("spend_step", "Spend one move from the room's budget per ordinary action, including rejected actions.",
         "The room begins with a map-specific move budget and receives an ordinary action.",
         ["Decrease remaining moves by one, without crossing zero."], 1, ["select_control"],
         ["A blocked transfer or inactive bridge still spends one move."]),
    rule("transfer_bounds", "Guard a directed transfer by donor supply and receiving-column clearance along gravity's axis.",
         "A selected transfer control has an associated donor and receiver.",
         ["Reject the volume change when the donor is empty or the receiver has insufficient clearance."], 2, ["select_control"],
         ["The donor may shrink to zero in the source.", "An empty receiving side follows its wall or floor reserve; a carried token may require extra allowance when a separate floor limits extension."],
         ["reserve_floor", "wall", "column"]),
    rule("transfer_volume", "Shift a single map-sized quantum of white volume between two fixed columns; carry each column's attached tokens with its moving surface.",
         "The transfer passes its supply and clearance guard.",
         ["Shrink donor and expand receiver by the same axial length quantum, regardless of their crosswise widths.", "Move the donor's attached tokens with its receding surface and the receiver's with its advancing surface."],
         3, ["transfer_bounds"], ["Reverse flow requires a separately placed control.", "Columns stay anchored on the gravity-facing ends."],
         ["transfer", "column", "token"]),
    rule("match_goals", "Win once every colored token shares its axial position with a matching target marker on a wall adjacent to the token's current carrier.",
         "After the selected action and any completed exchange, evaluate all tokens.",
         ["Enter the won state if every colored token has a matching wall marker."], 5, ["spend_step"],
         ["A matching color on a non-adjacent wall, or a different axial position, does not count.", "Victory takes precedence on the last available action."],
         ["target", "token"]),
    rule("exhaust_budget", "Lose when the room runs out of moves with any token unmatched.",
         "The post-action goal test is false and remaining moves are zero.",
         ["Enter the lost state."], 6, ["spend_step", "match_goals"],
         ["No ordinary controls are available after loss."]),
]
EXTRA = [
    rule("swap_tokens", "An aligned bridge simultaneously exchanges the tokens carried by its two neighboring columns.",
         "The selected bridge has an adjacent column on each side with both moving surfaces flush with its fixed gravity-facing edge.",
         ["Transfer each side's token group to the opposite column, keeping the axial position and centering it across its destination carrier.", "Leave column volumes and the bridge's final position unchanged."],
         4, ["select_control", "transfer_volume"],
         ["One aligned side is insufficient.", "An empty token group can be exchanged with an occupied group.", "Source motion is animated, with one budget charge per user click."], ["bridge"]),
    rule("visual_controls", "Render floor and walls dark, column fill white, transfer controls blue and aligned bridges orange, with a crossing arrow motif.",
         "The active room is drawn after initialization or after an ordinary action.", [], 7, [],
         ["In the source, the light-gray and orange bridge appearances distinguish inactive from aligned."],
         ["reserve_floor", "wall", "transfer", "bridge", "column"], "presentation"),
    rule("visual_matching", "Show each colored moving token and its wall marker in the same palette color, and show a pink one-row remaining-budget bar.",
         "The room is drawn from current carrier ownership, surface positions and remaining moves.", [], 8, [],
         ["The source budget bar uses round(64 * remaining / maximum) with dark padding for the remainder.", "The goal strip shares the corresponding token's palette index."],
         ["target", "token"], "presentation"),
]

SELECTION = {
    "transfer_small": ("0021ayhektiwsl", "transfer", "Blue small transfer button."),
    "transfer_large": ("0023zpxhabfwya", "transfer", "Blue large transfer button."),
    "bridge_small": ("0005nxriaixjyr", "bridge", "Small gray exchange column when unaligned."),
    "bridge_large": ("0003qvhiakludh", "bridge", "Large gray exchange column when unaligned."),
    "arrows_small": ("0008rybtprnbie", "bridge-arrows", "Two small arrows mark an aligned exchange."),
    "arrows_large": ("0006mfbmvylbss", "bridge-arrows", "Two large arrows mark an aligned exchange."),
    "token_yellow": ("0015cltmlkogkc", "token", "Small yellow moving token motif."),
    "token_green": ("0017pmjcrnwxxj", "token", "Small green moving token motif."),
    "token_violet": ("0018rxmsqpnhhx", "token", "Small violet moving token motif."),
    "target_yellow": ("0009vwghyhtilb", "target", "Yellow matching wall marker."),
    "target_green": ("0011egrqhpaniv", "target", "Green matching wall marker."),
    "target_violet": ("0012efovcqtrsv", "target", "Violet matching wall marker."),
}

def main(source_path):
    source = load_module(source_path, "vc33_source")
    out = ROOT / "stage1"
    source_license = source_path.read_text(encoding="utf-8").split("\n\n", 1)[0]
    license_text = "\n".join(line.removeprefix("# ") if line != "#" else "" for line in source_license.splitlines())
    (out / "SOURCE-LICENSE-MIT.txt").write_text(license_text + "\n", encoding="utf-8")
    for kind, rules in (("core", CORE), ("additional", EXTRA)):
        write_json(out / f"{kind}_rules.json", dict(schema_version="pipeline-new/rules/v1",
                                                   game_id=GAME_ID, kind=kind, rules=rules))
    source_maps = []
    asset_map_ids = defaultdict(set)
    source_sprite_assets = {}
    for index, level in enumerate(source.levels, 1):
        map_id = f"source-{index}"
        entities = []
        goals = []
        for sprite_index, sprite in enumerate(level.get_sprites(), 1):
            role = next(ROLES[tag] for tag in sprite.tags if tag in ROLES)
            entity_id = f"{role}-{sprite_index}"
            sprite_id = sprite.name
            asset_map_ids[sprite_id].add(map_id)
            raw_pixels = sprite.pixels.tolist()
            source_sprite_assets[sprite_id] = {"pixels": raw_pixels, "role": role}
            props = dict(asset=sprite_id, rotation=sprite.rotation, width=sprite.width, height=sprite.height,
                         tags=list(sprite.tags), collidable=sprite.is_collidable, visible=sprite.is_visible, layer=sprite.layer)
            if role in {"token", "target"}:
                props["palette"] = next(x for row in raw_pixels for x in row if x in {11, 14, 15})
            if role == "token":
                goals.append(dict(token=entity_id, palette=props["palette"], rule="match_goals"))
            entities.append(dict(id=entity_id, type=role, position=[sprite.x, sprite.y],
                                 properties=props, rule_ids=ROLE_RULES[role]))
        move_limit = level.get_data("StepCounter")
        gravity = level.get_data("Gravity")
        rules = sorted({rule_id for e in entities for rule_id in e["rule_ids"]} | {"spend_step", "exhaust_budget"})
        width, height = level.grid_size
        source_maps.append(dict(id=map_id, width=width, height=height, entities=entities, goals=goals,
                                rule_ids=rules, initial=dict(remaining_moves=move_limit, gravity=gravity),
                                data=dict(move_limit=move_limit, transfer_quantum=sum(map(abs, gravity)))))
    write_json(out / "maps.json", dict(schema_version="pipeline-new/maps/v1", game_id=GAME_ID,
                                       entity_types={role: {"description": role.replace("_", " ")} for role in ROLES.values()},
                                       assets=source_sprite_assets, maps=source_maps))
    assets, groups = {}, defaultdict(list)
    for asset_id, (sprite_id, role, usage) in SELECTION.items():
        pixels = source.sprites[sprite_id].pixels.tolist()
        if role == "bridge-arrows":
            applies = sorted(asset_map_ids["0005nxriaixjyr" if asset_id.endswith("small") else "0003qvhiakludh"])
        else:
            applies = sorted(asset_map_ids[sprite_id])
        assets[asset_id] = dict(description=usage, roles=[role], usage=usage, pixels=pixels,
                                applicable_maps=applies, metadata=dict(sprite_name=sprite_id))
        groups[role].append(asset_id)
    notes = ["Source art is distributed under the ARC Prize Foundation MIT license.",
             "Negative indices are transparent. Palette index zero is visible white.",
             "Gravity axis, rotation and token palette determine original motif orientation.",
             "The campaign renderer may use original small motifs as reusable symbols on new layouts."]
    write_json(out / "visual_assets.json", dict(schema_version="pipeline-new/visual-assets/v1", game_id=GAME_ID,
                                               summary="VC33 movable volume, controls, colored tokens and matching wall markers.",
                                               palette=PALETTE, assets=assets,
                                               bindings=[dict(role=role, asset_ids=asset_ids, usage=f"Render the {role} role from current state.")
                                                         for role, asset_ids in groups.items()], notes=notes))
    snapshots = [(name, source.sprites[item["metadata"]["sprite_name"]].pixels.tolist() == item["pixels"])
                 for name, item in assets.items()]
    if not all(passed for _, passed in snapshots):
        raise AssertionError("Selected artwork changed during extraction")
    write_json(out / "artwork_audit.json", {"assets": dict(snapshots), "source_maps": len(source_maps)})

if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

