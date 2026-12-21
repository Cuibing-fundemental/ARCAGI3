"""Render the original rail-course interface from the logical state."""
import numpy as np
from arcengine import ActionInput, GameAction
from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.game_base import Action, GameBase, LevelSpec, StateBase


WHITE, LIGHT, MEDIUM, DARK, BLACK = 0, 1, 2, 4, 5
RED, ORANGE, CYAN, GREEN = 7, 8, 10, 11
GROUP_COLORS = (CYAN, 6, GREEN)


def horizontal(frame, y, x0, x1, color):
    frame[y, x0:x1 + 1] = color


def vertical(frame, x, y0, y1, color):
    frame[y0:y1 + 1, x] = color


def box(frame, x, y, radius, color):
    horizontal(frame, y - radius, x - radius, x + radius, color)
    horizontal(frame, y + radius, x - radius, x + radius, color)
    vertical(frame, x - radius, y - radius, y + radius, color)
    vertical(frame, x + radius, y - radius, y + radius, color)


def center_x(column):
    return 8 + 7 * column


def body_y(row):
    return 20 + 16 * row


def paint_chips(frame, x, y, colors):
    for offset, color in enumerate(colors):
        frame[y, x - 2 + 2 * offset] = color or DARK


def draw_controls(frame):
    # Left and right arrows plus the handle-cycle icon.
    for center, direction in ((42, -1), (51, 1)):
        horizontal(frame, 5, center - 2, center + 2, LIGHT)
        frame[4, center + direction] = LIGHT
        frame[6, center + direction] = LIGHT
    box(frame, 60, 5, 2, LIGHT)
    frame[3, 61] = BLACK
    frame[4, 61] = LIGHT


class Adapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        data = state.to_json()
        pixels = np.full((64, 64), BLACK, dtype=np.int8)
        remaining = data["actions_left"]
        total = level["action_limit"]
        width = (30 * remaining + total - 1) // total
        pixels[3:6, 4:34] = DARK
        pixels[3:6, 4:4 + width] = WHITE if width > 8 else ORANGE
        if data["hazards"]:
            for strike in range(data["strike_limit"]):
                pixels[7, 4 + 3 * strike:6 + 3 * strike] = RED if strike < data["strikes"] else DARK
        draw_controls(pixels)
        status = data["status"]
        if status != "running":
            pixels[1, 3:61] = GREEN if status == "won" else RED

        for group in data["groups"]:
            y = body_y(group["row"])
            horizontal(pixels, y, center_x(0), center_x(data["width"] - 1), DARK)
            for x in range(data["width"]):
                pixels[y, center_x(x)] = MEDIUM

        for row, column in data["hazards"]:
            x, y = center_x(column), body_y(row)
            pixels[y - 2:y + 3, x - 3:x + 4] = RED
            for offset in (-2, 0, 2):
                pixels[y - 1:y + 2, x + offset] = BLACK
        for row, column in data["walls"]:
            x, y = center_x(column), body_y(row)
            pixels[y - 10:y - 2, x - 1:x + 2] = MEDIUM

        for patch in data["pigment"]:
            x, y = center_x(patch["x"]), body_y(patch["row"])
            horizontal(pixels, y + 3, x - 2, x + 2, ORANGE)
            paint_chips(pixels, x, y + 4, patch["slots"])

        for dock, matched in zip(data["docks"], data["matches"]):
            x, y = center_x(dock["x"]), body_y(dock["row"])
            outline = (GREEN if matched else
                       GROUP_COLORS[dock["row"]] if dock["key"] is not None else LIGHT)
            box(pixels, x, y, 3, outline)
            if dock["key"] is None:
                paint_chips(pixels, x, y + 5, dock["colors"])

        for group_index, group in enumerate(data["groups"]):
            y = body_y(group["row"])
            center = center_x(group["center"])
            body_color = GROUP_COLORS[group["row"]]
            for handle_index, column in enumerate(group["handles"]):
                x, handle_y = center_x(column), y - 5 - 2 * handle_index
                horizontal(pixels, handle_y, min(x, center), max(x, center), DARK)
                vertical(pixels, center, handle_y, y - 1, MEDIUM)
            for handle_index, column in enumerate(group["handles"]):
                x, handle_y = center_x(column), y - 5 - 2 * handle_index
                selected = data["selected"] == [group_index, handle_index]
                horizontal(pixels, handle_y, x - 1, x + 1, WHITE if selected else body_color)
                if selected:
                    pixels[handle_y - 1, x] = WHITE
            color = WHITE if group["paintable"] else body_color
            pixels[y - 1:y + 2, center - 1:center + 2] = color
            if group["paintable"]:
                horizontal(pixels, y + 1, center - 2, center + 2, BLACK)
                paint_chips(pixels, center, y + 1, group["paint"])

        return pixels

    def to_arc_action(self, action: Action) -> ActionInput:
        return ActionInput(id=GameAction.from_id(action))

    def from_arc_action(self, arc_action: ActionInput) -> Action:
        return arc_action.id.value


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> Adapter:
    return Adapter(game, levels, seed)

