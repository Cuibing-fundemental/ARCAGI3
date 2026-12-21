"""Render the original relay lessons in a live ARC engine session."""
import json
from pathlib import Path

import numpy as np
from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.game_base import GameBase, LevelSpec, StateBase

ASSETS = json.loads(Path(__file__).with_name("visual_assets.json").read_text(encoding="utf-8"))["assets"]


class RelayAdapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        frame = np.full((64, 64), 5, dtype=np.int16)
        cell_size, left, top = state.screen_geometry()
        frame[top:top + state.height * cell_size, left:left + state.width * cell_size] = 4

        def stamp(point, role, color=None, rotate=False):
            if not state.inside(point):
                return
            x, y = point
            glyph = np.array(ASSETS[role]["pixels"])
            if rotate:
                glyph = glyph.T
            if color is not None:
                glyph[glyph >= 0] = color
            margin = (cell_size - glyph.shape[0]) // 2
            start_x = left + cell_size * x + margin
            start_y = top + cell_size * y + margin
            tile = frame[start_y:start_y + glyph.shape[0], start_x:start_x + glyph.shape[1]]
            np.copyto(tile, glyph, where=glyph >= 0)

        selected = state.controls[state.selected]
        for index, axis in enumerate(state.axes):
            vertical = axis.orientation == "vertical"
            length = state.height if vertical else state.width
            color = 11 if selected == ("axis", index) else 9 if axis.movable else 3
            for offset in range(length):
                cell = (axis.position, offset) if vertical else (offset, axis.position)
                stamp(cell, "axis", color, rotate=not vertical)
        for point in state.reflections():
            stamp(point, "shadow")
        for index, piece in enumerate(state.pieces):
            color = {"both": 10, "vertical": 6, "horizontal": 8}[piece.filter_mode]
            for point in piece.footprint():
                stamp(point, "piece", color)
        occupied = state.occupancy() | state.reflections()
        for point in state.goals:
            stamp(point, "goal", 1 if point in occupied else 12)

        if selected[0] == "piece":
            x, y = state.pieces[selected[1]].pivot
            frame[top + y * cell_size, left + x * cell_size] = 11

        frame[1:3, 2:62] = 3
        filled = 60 * state.allowance // state.budget
        frame[1:3, 2:2 + filled] = 10 if state.allowance > 1 else 7
        if state.undo_enabled:
            frame[4, 2:6] = 14 if state.history else 3
        return frame


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> RelayAdapter:
    return RelayAdapter(game, levels, seed)