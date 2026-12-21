"""Composite live rails and colored markers through the native ARC camera."""
from math import ceil
from pathlib import Path

import numpy as np

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json
from pipeline_new.rendering import render_reference


ARTWORK = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]


def motif(asset, point, *, layer=0, rotation=0, remap=None, scale=1):
    pixels = ARTWORK[asset]["pixels"]
    if remap:
        pixels = [[remap.get(pixel, pixel) for pixel in row] for row in pixels]
    return dict(x=point[0], y=point[1], layer=layer, rotation=rotation, scale=scale, pixels=pixels)


def solid(point, width, height, color, layer):
    return dict(x=point[0], y=point[1], layer=layer, pixels=[[color] * width for _ in range(height)])


class Adapter(AdapterBase):
    def render_state(self, state, level):
        boxes = level["art"]
        area_x, area_y, width, height = level["bounds"]
        artwork = [
            solid((area_x, area_y), width, height, 4, -1),
            solid((0, 54), 64, 10, 4, -1),
        ]
        for x, y, width, height in state.tracks:
            artwork.append(motif(boxes["track"], (x, y), layer=-1, rotation=90 if width > height else 0))
        for stop in state.stops:
            artwork.append(solid(stop, 6, 6, 5, 0))

        colors = {(x, y): color for x, y, color in state.tokens}
        winning_cells = set()
        for index, (rail, spec) in enumerate(zip(state.rails, level["rails"], strict=True)):
            active = index == state.selected
            body = boxes["body"]
            tint = {4: 0} if active else None
            layer = 1 if rail.rotation in (0, 180) else 0
            artwork.append(motif(spec["head"], rail.origin, rotation=rail.rotation, layer=2, remap=tint))
            template = spec["template"]
            artwork.append(motif(spec["head"], template["origin"], rotation=template["rotation"],
                                 layer=2, remap=tint))
            for point in rail.cells:
                artwork.append(motif(body, point, rotation=rail.rotation, layer=layer,
                                     remap={2: 1, 3: 2} if active else None))
            heading = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}[template["rotation"]]
            tx, ty = template["origin"]
            artwork.append(motif(body, (tx, ty), rotation=template["rotation"], layer=layer,
                                 remap={2: 1, 3: 2} if active else None))
            carried_cells = [cell for cell in rail.cells if cell in colors]
            carried = [colors[cell] for cell in carried_cells]
            if state.status.value == "won":
                winning_cells.update(carried_cells)
            for number, color in enumerate(state.targets[index], 1):
                x, y = tx + heading[0] * 6 * number, ty + heading[1] * 6 * number
                artwork.append(motif(body, (x, y), rotation=template["rotation"], layer=layer,
                                     remap={2: 1, 3: 2} if active else None))
                artwork.append(motif(boxes["token"], (x, y), layer=2, remap={8: color}))
                if number <= len(carried) and carried[number - 1] == color and state.status.value != "won":
                    artwork.append(motif(boxes["match"], (x + 1, y + 1), layer=2))

        for x, y, color in state.tokens:
            artwork.append(motif(boxes["token"], (x, y), layer=2,
                                 remap={8: 0 if (x, y) in winning_cells else color}))
        frame = render_reference({"camera": level["camera"]}, artwork)
        amount = ceil(64 * state.remaining / level["limit"])
        frame[53] = [2] * amount + [3] * (64 - amount)
        return np.asarray(frame)


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
