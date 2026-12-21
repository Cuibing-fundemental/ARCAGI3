"""Pure geometric stencil rules for newly authored press-room puzzles."""
from __future__ import annotations

from dataclasses import dataclass, replace

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


RING = ((1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0))
MOVE = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


def broad_contains(station, x, y, size):
    return (y < size // 2, y <= x, x >= size // 2, x + y >= size - 1,
            y >= size // 2, x <= y, x < size // 2, x + y <= size - 1)[station]


def detail_contains(station, x, y, size):
    middle_x = size // 2 - 2 <= x < size // 2 + 2
    middle_y = size // 2 - 2 <= y < size // 2 + 2
    return {
        0: y < 3 and middle_x,
        2: x >= size - 3 and middle_y,
        4: y >= size - 3 and middle_x,
        6: x < 3 and middle_y,
    }.get(station, False)


def inside(point, origin, size):
    x, y = point
    ox, oy = origin
    width, height = size
    return ox <= x < ox + width and oy <= y < oy + height


def center(origin, size):
    return encode_click(origin[0] + size[0] // 2, origin[1] + size[1] // 2)


@dataclass(frozen=True)
class State(StateBase):
    panel: tuple[int, ...]
    target: tuple[int, ...]
    size: int
    station: int
    palette: tuple[int, ...]
    swatches: tuple[tuple[int, int], ...]
    swatch_size: tuple[int, int]
    detail_boxes: tuple[tuple[tuple[int, int], tuple[int, int]] | None, ...]
    selected: int
    turns: int
    budget: int

    @property
    def ink(self):
        return self.palette[self.selected]

    def to_json(self):
        return {
            "panel": list(self.panel), "target": list(self.target), "size": self.size,
            "station": self.station, "palette": list(self.palette), "selected": self.selected,
            "swatches": [list(point) for point in self.swatches], "swatch_size": list(self.swatch_size),
            "detail_boxes": [[list(box[0]), list(box[1])] if box else None for box in self.detail_boxes],
            "turns": self.turns, "budget": self.budget,
        }


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        detail_boxes = tuple(
            (tuple(station["detail"]["position"]), tuple(station["detail"]["size"]))
            if level["detail_enabled"] and "detail" in station else None for station in level["stations"]
        )
        return State(
            tuple(level["initial"]), tuple(level["target"]), level["panel_size"], level["initial_station"],
            tuple(swatch["color"] for swatch in level["swatches"]),
            tuple(tuple(swatch["position"]) for swatch in level["swatches"]),
            tuple(level["swatch_size"]), detail_boxes, level["initial_swatch"], 0, level["budget"],
        )

    def get_status(self, state):
        if state.turns >= state.budget:
            return GameStatus.LOST
        size = state.size
        for index, (actual, expected) in enumerate(zip(state.panel, state.target)):
            y, x = divmod(index, size)
            if x != y and x + y != size - 1 and actual != expected:
                return GameStatus.RUNNING
        return GameStatus.WON

    def get_actions(self, state):
        return () if self.is_terminal(state) else (1, 2, 3, 4, 5, 6)

    def search_actions(self, state):
        available = self.get_actions(state)
        if not available:
            return ()
        detail = state.detail_boxes[state.station]
        useful_clicks = tuple(center(origin, state.swatch_size) for origin in state.swatches)
        # Layout validation guarantees that every tool has a separate exposed hitbox
        # and that the bottom right pixel is outside every tool.
        return available[:-1] + useful_clicks + ((center(*detail),) if detail else ()) + (encode_click(63, 63),)

    def paint(self, state, predicate, rule):
        panel = tuple(state.ink if predicate(state.station, index % state.size, index // state.size, state.size)
                      else pixel for index, pixel in enumerate(state.panel))
        after = replace(state, panel=panel)
        events = [rule]
        if self.is_goal(after):
            if panel != state.target:
                events.append("masked_goal")
            events.append("match_pattern")
        return TransitionOutcome(after, tuple(events))

    def resolve_transition(self, state, action):
        state = replace(state, turns=state.turns + 1)
        if state.turns >= state.budget:
            return TransitionOutcome(state, ("turn_cap",))
        if action in MOVE:
            dx, dy = MOVE[action]
            x, y = RING[state.station]
            point = (x + dx, y + dy)
            if point in RING:
                return TransitionOutcome(replace(state, station=RING.index(point)), ("move_station",))
        elif action == 5:
            return self.paint(state, broad_contains, "stamp_panel")
        else:
            point = decode_click(action)
            detail = state.detail_boxes[state.station]
            if detail and inside(point, *detail):
                return self.paint(state, detail_contains, "fine_stencil")
            for index, origin in enumerate(state.swatches):
                if inside(point, origin, state.swatch_size):
                    events = ("select_ink",) if index != state.selected else ()
                    return TransitionOutcome(replace(state, selected=index), events)
        return TransitionOutcome(state, ())

    def validate_level(self, level):
        size = level["panel_size"]
        if len(level["initial"]) != size ** 2 or len(level["target"]) != size ** 2:
            return ["Target and work raster sizes must match the declared square."]
        if level["initial_swatch"] >= len(level["swatches"]):
            return ["The selected swatch index is unavailable."]
        stations = level["stations"]
        if [station["index"] for station in stations] != list(range(len(RING))):
            return ["Place all eight compass stations in their logical order."]
        detail_stations = [i for i, station in enumerate(stations) if "detail" in station]
        if detail_stations != [0, 2, 4, 6]:
            return ["Only cardinal stations must have detail placement geometry."]
        state = self.initial_game(level, 0)
        swatches = [(origin, state.swatch_size) for origin in state.swatches]
        swatch_pixels = [self.box_pixels(*box) for box in swatches]
        for index, pixels in enumerate(swatch_pixels):
            if not pixels or any(pixels & other for other in swatch_pixels[:index]):
                return ["Each swatch must have a separate on-screen hitbox."]
        palette_pixels = set().union(*swatch_pixels)
        if (63, 63) in palette_pixels:
            return ["Reserve the bottom-right pixel as a representative miss."]
        for detail in state.detail_boxes:
            if detail:
                pixels = self.box_pixels(*detail)
                if not pixels or (63, 63) in pixels or pixels & palette_pixels:
                    return ["The active detail hitbox must stay disjoint from all swatches."]
        return []

    def box_pixels(self, origin, size):
        x, y = origin
        width, height = size
        if not (0 <= x < x + width <= 64 and 0 <= y < y + height <= 64):
            return set()
        return {(column, row) for row in range(y, y + height) for column in range(x, x + width)}

    def exposed_rules(self, level):
        always = ("turn_cap", "move_station", "select_ink", "stamp_panel", "match_pattern", "masked_goal")
        return always + (("fine_stencil",) if level["detail_enabled"] else ())


def create_game():
    return Game()
