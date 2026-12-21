"""Render the standalone 5-by-5 click course through the common ARC adapter."""
import numpy as np

from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.game_base import GameBase, LevelSpec, StateBase

WHITE, LIGHT, GRID, DIM, BLACK = 0, 1, 3, 4, 5
RED, ORANGE, GREEN = 7, 8, 11
GROUP_COLORS = (10, 6, 14)


def center(cell):
    x, y = cell
    return 8 + 12 * x, 8 + 12 * y


def outline(frame, x, y, radius, color):
    frame[y - radius, x - radius:x + radius + 1] = color
    frame[y + radius, x - radius:x + radius + 1] = color
    frame[y - radius:y + radius + 1, x - radius] = color
    frame[y - radius:y + radius + 1, x + radius] = color


def link(frame, x, y, goal_x, goal_y):
    dx = abs(goal_x - x)
    dy = -abs(goal_y - y)
    sx = 1 if x < goal_x else -1
    sy = 1 if y < goal_y else -1
    error = dx + dy
    while True:
        if frame[y, x] == BLACK:
            frame[y, x] = DIM
        if (x, y) == (goal_x, goal_y):
            break
        doubled = 2 * error
        if doubled >= dy:
            error += dy
            x += sx
        if doubled <= dx:
            error += dx
            y += sy


class Adapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        data = state.to_json()
        frame = np.full((64, 64), BLACK, dtype=np.int8)
        for line in range(2, 63, 12):
            frame[2:63, line] = GRID
            frame[line, 2:63] = GRID

        remainder = data["actions_left"]
        limit = level["action_limit"]
        bar_height = (60 * remainder + limit - 1) // limit
        frame[2:62, 0] = DIM
        frame[62 - bar_height:62, 0] = WHITE if bar_height > 15 else ORANGE
        if data["hazards"]:
            for index in range(data["strike_limit"]):
                frame[4 + index * 6:7 + index * 6, 63] = RED if index < data["strikes"] else DIM
        if data["status"] != "running":
            frame[0, 2:62] = GREEN if data["status"] == "won" else RED

        groups = data["groups"]
        colors = {group["key"]: GROUP_COLORS[index] for index, group in enumerate(groups)}
        for index, group in enumerate(groups):
            body_x, body_y = center(group["center"])
            body_x += 4 * (index - 1)
            for cell in group["handles"]:
                x, y = center(cell)
                link(frame, x, y - 3, body_x, body_y)

        for cell in data["walls"]:
            x, y = center(cell)
            frame[y - 4:y + 5, x - 4:x + 5] = LIGHT
            frame[y - 3:y + 4:2, x - 4:x + 5] = GRID

        for cell in data["hazards"]:
            x, y = center(cell)
            for offset in (-4, -2, 0, 2, 4):
                frame[y + offset, x + offset] = RED
                frame[y + offset, x - offset] = RED

        for patch in data["pigment"]:
            x, y = center(patch["cell"])
            frame[y + 2, x - 2:x + 3] = ORANGE
            for index, color in enumerate(patch["slots"]):
                frame[y + 3, x - 2 + 2 * index] = color or DIM

        for dock, matched in zip(data["docks"], data["matches"]):
            x, y = center(dock["cell"])
            outline(frame, x, y, 5, GREEN if matched else colors.get(dock["key"], LIGHT))
            if dock["key"] is None:
                for index, color in enumerate(dock["colors"]):
                    frame[y + 4, x - 2 + 2 * index] = color

        for group_index, group in enumerate(groups):
            x, y = center(group["center"])
            x += 4 * (group_index - 1)
            color = colors[group["key"]]
            frame[y - 1, x - 1:x + 2] = color
            frame[y + 1, x - 1:x + 2] = color
            if group["paintable"]:
                frame[y, x - 1:x + 2] = [value or DIM for value in group["paint"]]
            else:
                frame[y, x - 1:x + 2] = color

            for handle_index, cell in enumerate(group["handles"]):
                handle_x, handle_y = center(cell)
                selected = data["selected"] == [group_index, handle_index]
                frame[handle_y - 4, handle_x - 1:handle_x + 2] = WHITE if selected else color
                frame[handle_y - 3, handle_x] = WHITE if selected else color
                if selected:
                    frame[handle_y - 4, handle_x - 2] = WHITE
                    frame[handle_y - 4, handle_x + 2] = WHITE

        return frame


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> Adapter:
    return Adapter(game, levels, seed)

