"""Render all configured maps through the same indexed sprite and link pipeline."""
from copy import deepcopy

import numpy as np

from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.game_base import GameBase, LevelSpec, StateBase
from pipeline_new.rendering import render_reference


def paint_link(frame, start, end, color, allowed):
    x, y = start
    goal_x, goal_y = end
    dx = abs(goal_x - x)
    dy = abs(goal_y - y)
    sx = 1 if x < goal_x else -1
    sy = 1 if y < goal_y else -1
    error = dx - dy
    while True:
        if 0 <= x < 64 and 0 <= y < 64 and frame[y, x] in allowed:
            frame[y, x] = color
        if (x, y) == (goal_x, goal_y):
            return
        doubled_error = error * 2
        if doubled_error > -dy:
            x += sx
            error -= dy
        if doubled_error < dx:
            y += sy
            error += dx


def set_center(sprite, point):
    x, y = point
    sprite["x"] = x - len(sprite["pixels"][0]) // 2
    sprite["y"] = y - len(sprite["pixels"]) // 2


def tint(sprite, original, color):
    sprite["pixels"] = [[color if cell == original else cell for cell in row]
                        for row in sprite["pixels"]]


class Adapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        config = level["visual"]
        scene = deepcopy(config["scene"])
        instances = scene["instances"]
        link_pairs = []
        for group_index, (group, binding) in enumerate(zip(state.groups, config["bindings"], strict=True)):
            set_center(instances[binding["body"]], group.body)
            dock = instances[binding["dock"]]
            set_center(dock, group.target)
            if group.body == group.target:
                tint(dock, binding["dock_color"], binding["matched_color"])
            for handle_index, (point, index) in enumerate(zip(group.handles, binding["handles"], strict=True)):
                sprite = instances[index]
                set_center(sprite, point)
                if state.selected == (group_index, handle_index):
                    tint(sprite, binding["handle_color"], binding["selected_color"])
                link_pairs.append((point, group.body))

        frame = np.asarray(render_reference(scene), dtype=np.int8)
        meter = config["meter"]
        height = round(64 * state.clicks_left / level["action_limit"])
        frame[:, 0] = meter["background"]
        frame[64 - height:, 0] = meter["fill"]
        links = config["links"]
        for start, end in link_pairs:
            paint_link(frame, start, end, links["color"], links["backgrounds"])
        signal = config.get("signal")
        if signal and state.status.value in signal["colors"]:
            x, y, width = signal["rect"]
            frame[y, x:x + width] = signal["colors"][state.status.value]
        return frame


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> Adapter:
    return Adapter(game, levels, seed)

