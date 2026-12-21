"""Place the native object families in a new two-group court."""
from copy import deepcopy
import json
from pathlib import Path

CAMERA = {"x": 0, "y": 0, "width": 64, "height": 64, "background": 5, "letter_box": 5}
FAMILIES = {"cyan": ("pumlzd", 15), "amber": ("orrqlj", 12), "green": ("grhcew", 14)}
POST = [[-1, 3, -1], [3, 2, 3], [-1, 3, -1]]


def instance(point, art):
    pixels = deepcopy(art["pixels"])
    return {**art, "pixels": pixels, "x": point[0] - len(pixels[0]) // 2,
            "y": point[1] - len(pixels) // 2, "visible": True}


def build_level(logical):
    assets = json.loads((Path(__file__).resolve().parents[1] / "stage3/visual_assets.json").read_text())["assets"]
    level = deepcopy(logical)
    # Static beveled banks leave the authored sockets and landing posts in clear space.
    terrain = [[-1] * 64 for _ in range(64)]
    for y in range(64):
        for x in range(64):
            if x + y < 10 or 63 - x + y < 6 or x + 63 - y < 8 or 126 - x - y < 15:
                terrain[y][x] = 2
    instances = [{"pixels": terrain, "x": 0, "y": 0, "visible": True, "layer": -1, "name": "banks"}]
    instances.extend(instance(point, {"name": "landing-post", "pixels": POST, "layer": -1})
                     for point in level["anchors"])
    bindings = []
    for group in level["groups"]:
        family_name, tint = FAMILIES[group["key"]]
        art = {}
        for role, prefix, layer in (("body", "roefwu", 1), ("handle", "roefwulewcui", 0), ("dock", "flkdtg", 0)):
            name = f"{prefix}-{family_name}"
            art[role] = {"name": name, "pixels": assets[name]["pixels"], "layer": layer}
        body = len(instances)
        center = tuple(sum(values) // len(group["handles"]) for values in zip(*group["handles"]))
        instances.append(instance(center, art["body"]))
        dock = len(instances)
        instances.append(instance(group["target"], art["dock"]))
        first = len(instances)
        for point in group["handles"]:
            handle = instance(point, art["handle"])
            handle["pixels"] = [[3 if value == 0 else value for value in row] for row in handle["pixels"]]
            instances.append(handle)
        bindings.append({"body": body, "dock": dock, "handles": list(range(first, len(instances))),
                         "handle_color": 3, "selected_color": 0, "dock_color": tint, "matched_color": 11})
    level["visual"] = {"scene": {"camera": CAMERA, "instances": instances}, "bindings": bindings,
                       "links": {"color": 1, "backgrounds": [5, 10]}, "meter": {"background": 5, "fill": 0}}
    return level
