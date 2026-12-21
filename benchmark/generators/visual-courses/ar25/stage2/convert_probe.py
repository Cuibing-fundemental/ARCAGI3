"""Convert the captured SDK layout using its semantic artwork bindings."""
from pathlib import Path

from pipeline_new.common import read_json, write_json

HERE = Path(__file__).resolve().parent
source = HERE.parent / "stage1"
layout = read_json(source / "visual_probe_layout.json")
assets = read_json(source / "visual_assets.json")["assets"]


def instances(role):
    name = assets[role]["metadata"]["sprite_name"]
    return [sprite for sprite in layout["instances"] if sprite["name"] == name and sprite["visible"]]


relay, = instances("relay_elbow")
axis, = instances("vertical_axis")
width, height = layout["grid_size"]
shape = [[x, y] for y, row in enumerate(relay["pixels"]) for x, value in enumerate(row) if value >= 0]
write_json(HERE / "visual_probe_map.json", {
    "id": "official-level-one-visual-probe", "width": width, "height": height,
    "pieces": [{"pivot": [relay["x"], relay["y"]], "shape": shape, "fixed": False,
                "filter": "both", "spin_axis": "none"}],
    "axes": [{"orientation": "vertical", "position": axis["x"], "movable": False}],
    "goals": [[sprite["x"], sprite["y"]] for sprite in instances("socket")],
    "budget": layout["parameters"]["StepCounter"], "undo": False,
})
