"""Render program slots, cards, references, and the remaining energy meter."""
from functools import lru_cache
from pathlib import Path

from arcengine import Camera, Sprite

from pipeline_new.adapter_base import AdapterBase
from pipeline_new.common import read_json


@lru_cache(maxsize=1)
def assets():
    return read_json(Path(__file__).with_name("visual_assets.json"))["assets"]


def motif(role, x, y, color=None, layer=None):
    art = assets()[role]
    pixels = art["pixels"]
    if color is not None:
        pixels = [[color if value >= 0 else value for value in row] for row in pixels]
    return Sprite(pixels, x=x, y=y, layer=art["metadata"]["layer"] if layer is None else layer)


def side_frame(width, height, color, corner=None):
    pixels = [[-1] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            dx, dy = min(x, width - 1 - x), min(y, height - 1 - y)
            if (dx == 0 and (corner is None or dy < corner)) or (dy == 0 and (corner is None or dx < corner)):
                pixels[y][x] = color
    return pixels


class Adapter(AdapterBase):
    def render_state(self, state, level):
        sprites = []
        root_bounds = None
        for color, row in state.board.rows:
            x, y = state.board.slots[row[0]]
            width = len(row) * 6 + 4
            bounds = (x - 2, y - 2, width)
            if root_bounds is None:
                root_bounds = bounds
            sprites.append(Sprite(side_frame(width, 10, color), x=x - 2, y=y - 2, layer=0))
        for index, ((x, y), card) in enumerate(zip(state.board.positions, state.cards)):
            role, color = card if card is not None else ("socket", None)
            sprites.append(motif(role, x, y, color))
            if index == state.selected:
                sprites.append(motif("selection", x, y, 0, 1))
        x, y, width = root_bounds
        if state.status.value != "won":
            sprites.append(Sprite(side_frame(width + 2, 12, 0, corner=3), x=x - 1, y=y - 1, layer=10))
        left = level["reference_x"]
        won = state.status.value == "won"
        for index, color in enumerate(state.board.expected):
            x = left + index * 7
            sprites.append(motif("goal_backdrop", x - 1, 0, 0 if won else 5))
            goal = motif("goal", x, 1, color)
            if won:
                goal.pixels[1:-1, 1:-1] = color
            sprites.append(goal)
        camera = Camera(width=64, height=64, background=4, letter_box=3)
        frame = camera.render(sprites)
        filled = (64 * state.energy + state.board.maximum - 1) // state.board.maximum
        frame[53, :] = 3
        frame[53, :filled] = 2
        return frame


def create_adapter(game, levels, seed=0):
    return Adapter(game, levels, seed)
