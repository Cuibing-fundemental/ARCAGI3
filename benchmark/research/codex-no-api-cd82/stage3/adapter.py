"""ARC rendering and discrete action translation for the signal panel."""
from pathlib import Path
import json

import numpy as np
from arcengine import ActionInput, GameAction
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
        fine_cell = state.fine_cells[state.station] if state.fine_cells else None
        draw_panel(frame, state.panel, 35, state.shape, state.match_cells, state.stencils[state.station], fine_cell)
        for index, ink in enumerate(state.palette):
            left = 4 + index * 6
            frame[45:50, left:left + 5] = INKS[ink]
            if index == state.ink:
                frame[51, left:left + 5] = WHITE
        for index in range(len(state.stencils)):
            left = 36 + index * 4
            frame[47:50, left:left + 3] = WHITE if index == state.station else OUTLINE
        remaining = 60 * (state.turn_limit - state.turns) // state.turn_limit
        frame[58:60, 2:62] = OUTLINE
        frame[58:60, 2:2 + remaining] = 11
        return frame

    def to_arc_action(self, action):
        return ActionInput(id=GameAction.from_id(action))

    def from_arc_action(self, arc_action):
        return arc_action.id.value


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
