"""Extract reusable MIT-licensed source artwork and layout measurements."""
from pathlib import Path

from pipeline_new.common import ROOT, file_hash, load_module, write_json
from pipeline_new.reference_contract import _sprite
from pipeline_new.visual_assets import PALETTE

HERE = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Kaggle-Starter/environment_files/official/cd82/fb555c5d/cd82.py"
ASSET_ROLES = {
    "chrome": ("gkyfnkvrty", "Static divider and tool-bar backdrop."),
    "swatch": ("pqkenviek", "Clickable palette tile, with its center remapped to the loaded ink."),
    "cursor": ("ydiwkzjkgl", "Palette marker drawn under the selected swatch."),
    "cardinal_stamp": ("oaoosfneq-oaanwen", "Rotated cardinal stamp tinted by the active ink."),
    "diagonal_stamp": ("oaoosfneq-laopvne", "Rotated diagonal stamp tinted by the active ink."),
    "detail": ("ctwspzkygu", "Clickable edge stamp at the active cardinal station."),
}


def extract():
    source = load_module(SOURCE, "cd82_visual_source")
    game = source.Cd82()
    inventory = {}
    for role, (name, description) in ASSET_ROLES.items():
        sprite = source.sprites[name]
        pixels = sprite.pixels.tolist()
        inventory[role] = {"description": description, "roles": [role],
                           "usage": "Compose this reusable role from current map state.",
                           "pixels": pixels,
                           "metadata": {"source_sprite": name, "layer": sprite.layer}}
    write_json(HERE / "visual_assets.json", {
        "schema_version": "pipeline-new/visual-assets/v1", "game_id": "cd82",
        "summary": "MIT source motifs. Target and work rasters are runtime entities.",
        "palette": PALETTE, "assets": inventory,
        "bindings": [{"role": key, "asset_ids": [key], "usage": value[1]} for key, value in ASSET_ROLES.items()],
    })
    write_json(HERE / "asset_fidelity.json", {
        "license": "MIT", "source_sha256": file_hash(SOURCE),
        "roles": {role: {"exact_match": source.sprites[name].pixels.tolist() == inventory[role]["pixels"],
                         "dimensions": list(source.sprites[name].pixels.shape[::-1])}
                  for role, (name, _) in ASSET_ROLES.items()},
    })
    license_text = "\n".join(line.removeprefix("#").removeprefix(" ") for line in SOURCE.read_text().splitlines()[:21])
    (HERE / "LICENSE").write_text(license_text + "\n", encoding="utf-8")
    write_json(HERE / "visual_probe.json", {
        "module": "cd82.py", "factory": "Cd82", "action": {"id": 6, "data": {"x": 37, "y": 4}},
        "region": [25, 24, 39, 33],
        "purpose": "Selecting white changes the active stamp from purple to white and moves the palette marker.",
    })
    rows = []
    for index in range(len(game._levels)):
        reference = source.Cd82()
        reference.set_level(index)
        level = reference.current_level
        instances = [_sprite(sprite) for sprite in level.get_sprites()]
        target = next(item for item in instances if item["name"].startswith("eoqnvkspoa-"))
        panel = next(item for item in instances if item["name"] == "xytrjjbyib")
        width, height = level.grid_size
        rows.append({
            "id": f"level_{index + 1}", "width": width, "height": height,
            "entities": [{"id": f"sprite_{i}", "type": "source_sprite", "position": [item["x"], item["y"]],
                          "properties": item, "rule_ids": []} for i, item in enumerate(instances)],
            "initial": {"ink": reference.knqmgavuh, "station": reference.xwmfgtlso,
                        "turn_limit": reference.iewrsdwok, "panel": panel["pixels"],
                        "detail_enabled": reference.yxjfgsdkm},
            "goals": [{"kind": "match_outside_both_diagonals", "target": target["pixels"]}],
            "rule_ids": [],
            "data": {"source_level": index + 1},
        })
    write_json(HERE / "maps.json", {
        "schema_version": "pipeline-new/maps/v1", "game_id": "cd82",
        "entity_types": {"source_sprite": {"description": "Initialized source sprite instance."}},
        "assets": {}, "maps": rows,
    })
    stations = []
    offsets = {0: (4, -6), 2: (10, 4), 4: (4, 10), 6: (-6, 4)}
    for index, (shape, x, y, rotation, _, _) in enumerate(game.nicoqsvlg):
        item = {"index": index, "position": [x, y], "rotation": rotation,
                "role": "cardinal_stamp" if shape == "horizontal" else "diagonal_stamp"}
        if index in offsets:
            dx, dy = offsets[index]
            sprite = source.sprites[ASSET_ROLES["detail"][0]].clone().set_rotation(rotation)
            item["detail"] = {"position": [x + dx, y + dy], "rotation": rotation,
                              "size": [sprite.width, sprite.height]}
        stations.append(item)
    write_json(HERE / "station_layout.json", {
        "stations": stations, "budget": game.iewrsdwok,
        "camera_colors": {"background": source.BACKGROUND_COLOR, "letter_box": source.PADDING_COLOR},
        "budget_colors": {"remaining": 4, "spent": 5},
    })


if __name__ == "__main__":
    extract()
