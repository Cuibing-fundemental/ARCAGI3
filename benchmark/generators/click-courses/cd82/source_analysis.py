"""Read source-only facts without exporting level layouts or original assets."""
from ast import Assign, Call, Constant, Dict, List, Name, parse
from collections import Counter
from pathlib import Path
import ast
import json
import sys

from pipeline_new.common import write_json


def assignment(module, variable):
    return next(statement.value for statement in module.body if isinstance(statement, Assign)
                and any(isinstance(target, Name) and target.id == variable for target in statement.targets))


def target_pixels(sprite):
    return ast.literal_eval(next(keyword.value for keyword in sprite.keywords if keyword.arg == "pixels"))


def main(source_path, output):
    module = parse((source_path / "cd82.py").read_text(encoding="utf-8"))
    metadata = json.loads((source_path / "metadata.json").read_text(encoding="utf-8"))
    level_nodes = assignment(module, "levels")
    sprite_nodes = assignment(module, "sprites")
    assert isinstance(level_nodes, List) and isinstance(sprite_nodes, Dict)
    sprites = {ast.literal_eval(key): value for key, value in zip(sprite_nodes.keys, sprite_nodes.values)}
    rows = []
    for index, node in enumerate(level_nodes.elts):
        arguments = {keyword.arg: keyword.value for keyword in node.keywords}
        placements = arguments["sprites"].elts
        target = target_pixels(sprites[f"eoqnvkspoa-pqwme{index + 1}-1"])
        inspected = Counter(color for y, row in enumerate(target) for x, color in enumerate(row)
                            if x != y and x != len(row) - 1 - y)
        colors = []
        fine_enabled = False
        for placement in placements:
            names = {value.value for value in ast.walk(placement)
                     if isinstance(value, Constant) and isinstance(value.value, str)}
            fine_enabled |= "ctwspzkygu" in names
            if "pqkenviek" not in names:
                continue
            ink = next((value.args[1].value for value in ast.walk(placement)
                        if isinstance(value, Call) and getattr(value.func, "attr", None) == "color_remap"), 0)
            colors.append(ink)
        rows.append({
            "id": f"original-{index + 1}",
            "engine_grid": list(ast.literal_eval(arguments["grid_size"])),
            "declared_sprite_count": len(placements),
            "target_shape": [len(target[0]), len(target)],
            "inspected_target_ink_histogram": dict(inspected),
            "palette_indices": colors,
            "initial_ink": 15,
            "initial_stamp_station": "north",
            "fine_enabled": fine_enabled,
            "human_baseline_actions": metadata["baseline_actions"][index],
        })
    mechanics = {
        "navigation": "Actions 1 to 4 move north, south, west, and east on a 3 by 3 ring. Its center is invalid and boundary attempts leave the station unchanged.",
        "palette": "ACTION6 on a swatch selects its center pixel color and moves the palette indicator.",
        "broad_stamp": "ACTION5 applies the active ink to a horizontal or vertical half, or to a triangular half, according to the active ring station. Old paint on those cells is replaced.",
        "fine_stamp": "From level three onward, ACTION6 on the active cardinal extension paints a centered strip along the corresponding edge. Diagonal stations have no extension.",
        "terminal": "After a broad or fine stroke, the editable 10 by 10 raster must match the target outside both diagonals. The 100-action cap is checked before action effects, including painting.",
        "action_interface": "Both stamp animations change paint once and settle before action completion. Missed clicks do not change ink or paint. The bottom-row meter shows remaining action budget.",
    }
    summary = {"game_id": "cd82", "source_version": metadata["game_id"], "scope": "source_mechanics_and_non_layout_statistics",
               "mechanics": mechanics, "maps": rows, "exact_layouts_exported": False, "source_assets_copied": False}
    write_json(output / "source_analysis.json", summary)
    reference = {
        "schema_version": "pipeline-new/maps/v1", "game_id": "cd82", "entity_types": {}, "assets": {},
        "maps": [
            {"id": row["id"], "width": row["engine_grid"][0], "height": row["engine_grid"][1], "entities": [],
             "initial": {"source_ink": row["initial_ink"], "source_station": row["initial_stamp_station"],
                         "source_action_limit": 100},
             "goals": [{"kind": "match_raster_outside_source_diagonals", "shape": row["target_shape"]}],
             "rule_ids": [], "data": row}
            for row in rows
        ],
    }
    write_json(output / "maps.json", reference)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
