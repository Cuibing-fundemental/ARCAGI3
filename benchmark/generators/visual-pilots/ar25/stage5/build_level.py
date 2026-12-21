"""Design a distinct one-board mirror puzzle using the extracted reusable motif."""
from pathlib import Path

from pipeline_new.common import read_json, write_json

HERE = Path(__file__).resolve().parent
assets = read_json(HERE.parent / "stage3" / "visual_assets.json")
pixels = assets["assets"]["relay_elbow"]["pixels"]
shape = [[x, y] for y, row in enumerate(pixels) for x, color in enumerate(row) if color >= 0]
target_piece = [5, 8]
target_axis = 10
landed = {(target_piece[0] + x, target_piece[1] + y) for x, y in shape}
sockets = landed | {(2 * target_axis - x, y) for x, y in landed}
write_json(HERE / "level.json", {
    "id": "twin-sockets", "width": 21, "height": 21,
    "pieces": [{"pivot": [3, 4], "shape": shape, "fixed": False,
                "filter": "both", "spin_axis": "none"}],
    "axes": [{"orientation": "vertical", "position": 8, "movable": True}],
    "goals": sorted(sockets), "budget": 8, "undo": False,
})
