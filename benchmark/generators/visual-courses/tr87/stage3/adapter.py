"""A common TR87 glyph renderer with configurable display geometry."""
from pathlib import Path

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json
from pipeline_new.rendering import render_reference


ART = read_json(Path(__file__).with_name("visual_assets.json"))["assets"]
TILE_COLORS = {"A": 10, "B": 7, "C": 11}


def sprite(asset, x, y, layer, *, rotation=0, scale=1):
    return {"pixels": ART[asset]["pixels"], "x": x, "y": y, "layer": layer,
            "rotation": rotation, "scale": scale}


def paint_row(tiles, values, alphabet, slots):
    for value, (x, y, rotation) in zip(values, slots, strict=True):
        tiles.append({"pixels": [[TILE_COLORS[alphabet]] * 7 for _ in range(7)],
                      "x": x - 1, "y": y - 1, "layer": -1})
        tiles.append(sprite(f"{alphabet}{value + 1}", x, y, 1, rotation=rotation))


def paint_cursor(tiles, positions, geometry):
    x, y, _ = positions[0]
    for side, (offset_x, offset_y, rotation) in enumerate(geometry["offsets"]):
        if geometry["style"] == "brace":
            tiles.append(sprite(f"cursor{len(positions)}", x + offset_x, y + offset_y, 2,
                                rotation=rotation))
        else:
            width = (len(positions) - 1) * 7 + 7
            tiles.append({"pixels": [[0] * width], "x": x + offset_x, "y": y + offset_y,
                          "layer": 2})


class RewriteAdapter(AdapterBase):
    def render_state(self, state, level):
        layout = level["layout"]
        tiles = [sprite(name, x, y, layer, rotation=rotation, scale=scale)
                 for name, x, y, layer, rotation, scale in layout["decoration"]]
        split = state.puzzle.split
        edit_slots = []
        for index, ((left, right), (left_slots, right_slots)) in enumerate(
                zip(state.effective_rules(), layout["rules"], strict=True)):
            left_alphabet, right_alphabet = ("B", "C") if split and index >= split else ("A", "B")
            paint_row(tiles, left, left_alphabet, left_slots)
            paint_row(tiles, right, right_alphabet, right_slots)
            edit_slots.extend((left_slots, right_slots))
        paint_row(tiles, state.puzzle.source, "A", layout["source"])
        paint_row(tiles, state.target(), "C" if split else "B", layout["target"])
        if state.status.value != "won":
            selected = ([layout["target"][state.selected]] if state.puzzle.mode == "target"
                        else edit_slots[state.selected])
            paint_cursor(tiles, selected, layout["cursor"])
        camera = {"x": 0, "y": 0, "width": 64, "height": 64,
                  "background": 2, "letter_box": 3}
        frame = render_reference({"camera": camera}, tiles)
        scaled = state.remaining * 64
        budget = state.puzzle.budget
        full = (scaled + budget - 1) // budget if layout["round_up"] else scaled // budget
        frame[63] = [1] * full + [4] * (64 - full)
        return frame


def create_adapter(game, levels, seed=0):
    return RewriteAdapter(game, levels, seed)
