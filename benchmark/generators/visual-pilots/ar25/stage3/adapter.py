"""Compose source-inspired mirror boards directly from the current relay state."""
from pathlib import Path

import numpy as np

from pipeline_new.adapter_base import AdapterBase, Frame
from pipeline_new.common import read_json
from pipeline_new.game_base import GameBase, LevelSpec, StateBase

ASSETS = read_json(Path(__file__).with_name("visual_assets.json"))
STYLE = next(row["parameters"] for row in ASSETS["bindings"] if row["role"] == "relay_elbow")
COLOR = STYLE["colors"]


def draw_allowance(frame, remaining, budget):
    colors = STYLE["allowance_colors"]
    segments = min(len(colors), (budget + 63) // 64)
    spent = budget - remaining
    if segments == 1:
        drained = (64 * spent + budget - 1) // budget
        frame[drained:, 63] = colors[0]
        return
    index, drained = divmod(spent, 64)
    if index >= segments:
        index, drained = segments - 1, 64
    frame[drained:, 63] = colors[index]
    if index + 1 < segments:
        frame[:drained, 63] = colors[index + 1]


def compose_scene(state):
    goals = set(state.goals)
    board = np.full((state.height, state.width), COLOR["background"], dtype=np.int8)
    scale, left, top = state.screen_geometry()
    active = state.controls[state.selected]
    markers = {}

    def mark(point, color, priority):
        if priority > markers.get(point, (0, -1))[1]:
            markers[point] = (color, priority)

    for index, axis in enumerate(state.axes):
        if axis.orientation == "vertical":
            cells = [(axis.position, y) for y in range(state.height)]
        else:
            cells = [(x, axis.position) for x in range(state.width)]
        for x, y in cells:
            board[y, x] = COLOR["axis"]
            if not axis.movable:
                mark((x, y), COLOR["fixed_axis"], 3)
            elif active == ("axis", index):
                mark((x, y), COLOR["active"], 2)
            else:
                mark((x, y), COLOR["inactive"], 1)

    for x, y in goals:
        board[y, x] = COLOR["socket"]

    actual, reflected = state.occupancy(), state.reflections()
    for x, y in reflected:
        board[y, x] = COLOR["projection"]
        if markers.get((x, y), (0, -1))[1] == 1:
            markers.pop((x, y))
    for index, piece in enumerate(state.pieces):
        for x, y in piece.footprint():
            if not state.inside((x, y)):
                continue
            board[y, x] = COLOR["real_relay"]
            if piece.fixed:
                mark((x, y), COLOR["fixed_relay"], 3)
            elif active == ("piece", index):
                mark((x, y), COLOR["active"], 2)
            else:
                mark((x, y), COLOR["inactive"], 1)
    for point in goals & (actual | reflected | markers.keys()):
        mark(point, COLOR["socket"], 4)

    frame = np.full((64, 64), COLOR["letter_box"], dtype=np.int8)
    scaled = board.repeat(scale, axis=0).repeat(scale, axis=1)
    frame[top:top + scaled.shape[0], left:left + scaled.shape[1]] = scaled
    for (x, y), (color, _) in markers.items():
        frame[top + scale * y + scale // 2, left + scale * x + scale // 2] = color
    draw_allowance(frame, state.allowance, state.budget)
    return frame


class MirrorAdapter(AdapterBase):
    def render_state(self, state: StateBase, level: LevelSpec) -> Frame:
        return compose_scene(state)


def create_adapter(game: GameBase, levels: list[LevelSpec], seed: int = 0) -> MirrorAdapter:
    return MirrorAdapter(game, levels, seed)
