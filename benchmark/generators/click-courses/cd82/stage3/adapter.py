"""Draw the generated signal panel and its real coordinate input affordances."""
from pathlib import Path
import json

import numpy as np
from pipeline_new.adapter_base import AdapterBase


INKS = (4, 10, 12, 8)
WHITE, BACKGROUND, OUTLINE, EXCLUDED = 0, 5, 3, 2
BADGE_SCALE = 2
ASSETS = json.loads(Path(__file__).with_name("visual_assets.json").read_text(encoding="utf-8"))["assets"]


def draw_badge(frame, asset_id, x, y):
    pixels = ASSETS[asset_id]["pixels"]
    for row, values in enumerate(pixels):
        for column, color in enumerate(values):
            if color >= 0:
                left, top = x + column * BADGE_SCALE, y + row * BADGE_SCALE
                frame[top:top + BADGE_SCALE, left:left + BADGE_SCALE] = color


def draw_panel(frame, colors, origin, shape, match_cells, broad_cells=(), fine_cell=None):
    width, height = shape
    scale = min(27 // width, 27 // height, 9)
    for index, color in enumerate(colors):
        x = origin + index % width * scale
        y = 15 + index // width * scale
        border = WHITE if index in broad_cells else OUTLINE
        frame[y:y + scale - 1, x:x + scale - 1] = border
        frame[y + 1:y + scale - 2, x + 1:x + scale - 2] = INKS[color]
        if index not in match_cells:
            for offset in range(1, scale - 2):
                frame[y + offset, x + offset] = EXCLUDED
        if index == fine_cell:
            frame[y + scale // 2, x + scale // 2] = WHITE


class Adapter(AdapterBase):
    def render_state(self, state, level):
        frame = np.full((64, 64), BACKGROUND, dtype=np.int8)
        draw_badge(frame, "reference_badge", 12, 7)
        draw_badge(frame, "work_badge", 46, 7)
        draw_panel(frame, state.target, 3, state.shape, state.match_cells)
        draw_panel(frame, state.panel, 35, state.shape, state.match_cells, state.broad_cells(), state.fine_cell())

        for index, (left, top, width, height) in enumerate(state.swatch_boxes()):
            frame[top:top + height, left:left + width] = INKS[state.palette[index]]
            if index == state.ink:
                frame[top + height + 1, left:left + width] = WHITE

        for y in range(3):
            for x in range(3):
                if (x, y) != (1, 1):
                    left, top = 36 + x * 8, 42 + y * 5
                    frame[top:top + 4, left:left + 5] = OUTLINE
        x, y = state.station_xy()
        left, top = 36 + x * 8, 42 + y * 5
        frame[top:top + 4, left:left + 5] = WHITE
        detail_box = state.detail_box()
        if detail_box is not None:
            left, top, width, height = detail_box
            frame[top + 1:top + height - 1, left + 1:left + width - 1] = INKS[state.palette[state.ink]]

        remaining = 60 * (state.turn_limit - state.turns) // state.turn_limit
        frame[58:60, 2:62] = OUTLINE
        frame[58:60, 2:2 + remaining] = 11
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
