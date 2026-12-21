"""Render native-grid cyclic tracks from their current logical arrangement."""
from pathlib import Path

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json
from pipeline_new.rendering import render_reference

ARTWORK = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]
CONTROL_ART = {-1: "switch_left", 1: "switch_right"}
DOCK_ART = {11: "dock_yellow", 12: "dock_orange"}


def tile_art(color):
    return [[color if pixel >= 0 else pixel for pixel in row] for row in ARTWORK["tile"]["pixels"]]


def sprite(x, y, pixels, layer):
    return {"x": x, "y": y, "layer": layer, "pixels": pixels}


def draw_track(track, cells, color):
    points = [cells[slot] for slot in track]
    result = []
    for (x, y), (next_x, next_y) in zip(points, points[1:] + points[:1]):
        if y == next_y:
            left = min(x, next_x)
            result.append(sprite(left, y + 1, [[color] * (abs(next_x - x) + 1)], 0))
        elif x == next_x:
            top = min(y, next_y)
            result.append(sprite(x + 1, top, [[color]] * (abs(next_y - y) + 1), 0))
    return result


class Adapter(AdapterBase):
    def render_state(self, state, level):
        style = level["style"]
        width, height = state.viewport
        camera = {"x": 0, "y": 0, "width": width, "height": height,
                  "background": style["background"], "letter_box": style["letter_box"]}
        instances = []
        for track, ink in zip(state.tracks, style["track_inks"]):
            if ink is not None:
                instances.extend(draw_track(track, state.cells, ink))
        for (x, y), color in zip(state.cells, state.pieces):
            if color >= 0:
                instances.append(sprite(x, y, tile_art(color), 2))
        for slot, color in state.docks:
            x, y = state.cells[slot]
            glyph = ARTWORK[DOCK_ART[color]]["pixels"]
            instances.append(sprite(x - 1, y - 1, glyph, 1))
        for control in state.controls:
            glyph = ARTWORK[CONTROL_ART[control.direction]]["pixels"]
            instances.append(sprite(control.x, control.y, glyph, 3))
            route_color = style["track_inks"][control.track]
            if route_color is not None:
                stripe = [[route_color] * control.width]
                instances.append(sprite(control.x, control.y + control.height, stripe, 3))
        frame = render_reference({"camera": camera}, instances)
        used = round(64 * (level["move_limit"] - state.remaining) / level["move_limit"])
        for y, row in enumerate(frame):
            row[0] = 5 if y < used else 14
        for index in range(style["page_count"]):
            x = 10 + 5 * index
            frame[1][x:x + 4] = [14 if index < style["page"] else 5] * 4
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
