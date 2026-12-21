"""Render generated volume puzzles with numbered controls and original motifs."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from pipeline_new.adapter_base import AdapterBase


FONT = {
    1: ("010", "110", "010", "010", "111"),
    2: ("110", "001", "010", "100", "111"),
    3: ("110", "001", "010", "001", "110"),
    4: ("101", "101", "111", "001", "001"),
    5: ("111", "100", "110", "001", "110"),
    6: ("011", "100", "110", "101", "010"),
}
COLOR_NAMES = {11: "green", 14: "purple", 15: "brown"}


@lru_cache(maxsize=1)
def load_art():
    package = json.loads(Path(__file__).with_name("visual_assets.json").read_text(encoding="utf-8"))
    return {name: np.asarray(asset["pixels"], dtype=np.int8) for name, asset in package["assets"].items()}


def draw_asset(frame, art, left, top, *, rotation=0):
    if rotation:
        art = np.rot90(art, rotation)
    height, width = art.shape
    target = frame[top:top + height, left:left + width]
    np.copyto(target, art, where=art >= 0)


def draw_digit(frame, digit, left, top, color=0):
    for row, pattern in enumerate(FONT[digit]):
        for col, bit in enumerate(pattern):
            if bit == "1":
                frame[top + row, left + col] = color


def draw_arrow(frame, left, top, color, *, double=False):
    frame[top + 1, left:left + 4] = color
    frame[top:top + 3, left + 3] = color
    if double:
        frame[top:top + 3, left] = color


class Adapter(AdapterBase):
    def render_state(self, state, level):
        art = load_art()
        frame = np.full((64, 64), 3, dtype=np.int8)
        frame[0, :] = 4
        filled = round(64 * state.remaining_moves / state.maximum_moves)
        frame[0, :filled] = 7
        centers = state.lane_centers

        for lane, (column, surface, tokens) in enumerate(zip(state.columns, state.surfaces, state.tokens)):
            center = centers[lane]
            floor = state.depth_y(column.anchor)
            top = state.depth_y(surface)
            draw_digit(frame, lane + 1, center - 1, 2)
            frame[state.depth_y(column.anchor - column.empty_capacity):floor + 2, center + 5] = 5
            frame[floor:floor + 2, center - 5:center + 6] = 5
            frame[top:floor, center - 5:center + 5] = 0
            frame[state.depth_y(column.anchor - column.loaded_capacity), center + 6] = 1
            if state.lengths[lane] == 0:
                frame[top, center - 5:center + 5] = 1
            for index, color in enumerate(tokens):
                draw_asset(frame, art[f"token_{COLOR_NAMES[color]}"], center - 6 + 3 * index, top - 3)

        frame[49:, :] = 4
        for control, rect in zip(state.controls, state.control_rects):
            if control.kind == "bridge":
                ready = state.bridge_ready(control)
                frame[rect.top:rect.bottom, rect.left:rect.right] = 12 if ready else 1
                if ready:
                    arrows = np.rot90(art["arrows_small"])
                    width = min(arrows.shape[1], rect.right - rect.left)
                    crop = (arrows.shape[1] - width) // 2
                    left = (rect.left + rect.right - width) // 2
                    draw_asset(frame, arrows[:, crop:crop + width], left, rect.top - 6)
                continue

            frame[rect.top:rect.bottom, rect.left:rect.right] = art["transfer_small"][0, 0]
            draw_digit(frame, control.first + 1, rect.left + 1, rect.top)
            draw_arrow(frame, rect.left + 5, rect.top + 1, 0)
            draw_digit(frame, control.second + 1, rect.left + 10, rect.top)
        markers = defaultdict(set)
        for target in state.targets:
            for lane in target.lanes:
                markers[lane, target.depth].add(target.color)
        for (lane, depth), colors in markers.items():
            for offset, color in enumerate(sorted(colors)):
                art_name = f"target_{COLOR_NAMES[color]}"
                draw_asset(frame, art[art_name], centers[lane] + 5 + 2 * offset, state.depth_y(depth) - 3)

        return frame


def create_adapter(game, levels, seed):
    return Adapter(game, levels, seed)

