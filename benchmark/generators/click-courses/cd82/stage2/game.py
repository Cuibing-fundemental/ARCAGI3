"""Original geometric signal-panel puzzle with ARC coordinate input."""
from __future__ import annotations

from dataclasses import dataclass, replace

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


RING = ((1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0))
DIRECTIONS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


def moved_station(station, action):
    x, y = RING[station]
    dx, dy = DIRECTIONS[action]
    destination = (x + dx, y + dy)
    return RING.index(destination) if destination in RING else station


def contains(box, x, y):
    left, top, width, height = box
    return left <= x < left + width and top <= y < top + height


def center_click(box):
    left, top, width, height = box
    return encode_click(left + width // 2, top + height // 2)


@dataclass(frozen=True)
class State(StateBase):
    shape: tuple[int, int]
    panel: tuple[int, ...]
    target: tuple[int, ...]
    palette: tuple[int, ...]
    stencils: tuple[tuple[int, ...], ...]
    stencil_stations: tuple[int, ...]
    fine_cells: tuple[int | None, ...]
    match_cells: tuple[int, ...]
    turn_limit: int
    station: int
    ink: int = 0
    turns: int = 0

    def to_json(self):
        return {
            "shape": list(self.shape),
            "panel": list(self.panel),
            "target": list(self.target),
            "palette": list(self.palette),
            "stencils": [list(stencil) for stencil in self.stencils],
            "stencil_stations": list(self.stencil_stations),
            "fine_cells": list(self.fine_cells),
            "match_cells": list(self.match_cells),
            "turn_limit": self.turn_limit,
            "station": self.station,
            "ink": self.ink,
            "turns": self.turns,
        }

    def station_xy(self):
        return RING[self.station]

    def stencil_index(self):
        if self.station not in self.stencil_stations:
            return None
        return self.stencil_stations.index(self.station)

    def broad_cells(self):
        index = self.stencil_index()
        return self.stencils[index] if index is not None else ()

    def fine_cell(self):
        index = self.stencil_index()
        return self.fine_cells[index] if self.fine_cells and index is not None else None

    def swatch_boxes(self):
        return tuple((4 + index * 9, 45, 6, 6) for index in range(len(self.palette)))

    def detail_box(self):
        if self.fine_cell() is None:
            return None
        x, y = self.station_xy()
        return 36 + x * 8, 42 + y * 5, 5, 4


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        stations = tuple(level["stencil_stations"])
        return State(
            shape=tuple(level["shape"]),
            panel=tuple(level["initial"]),
            target=tuple(level["target"]),
            palette=tuple(level["palette"]),
            stencils=tuple(tuple(cells) for cells in level["stencils"]),
            stencil_stations=stations,
            fine_cells=tuple(level.get("fine_cells", [])),
            match_cells=tuple(level.get("match_cells", range(len(level["initial"])))),
            turn_limit=level["turn_limit"],
            station=stations[0],
        )

    def get_actions(self, state):
        if self.is_terminal(state):
            return ()
        return (1, 2, 3, 4, 5, 6)

    def search_actions(self, state):
        keys = self.get_actions(state)
        if not keys:
            return ()
        detail_box = state.detail_box()
        swatches = tuple(center_click(box) for box in state.swatch_boxes())
        detail = (center_click(detail_box),) if detail_box else ()
        # Every swatch/detail rectangle has one outcome. All other pixels share a miss.
        return keys[:-1] + swatches + detail + (encode_click(63, 63),)

    def get_status(self, state):
        if state.turns >= state.turn_limit:
            return GameStatus.LOST
        if all(state.panel[cell] == state.target[cell] for cell in state.match_cells):
            return GameStatus.WON
        return GameStatus.RUNNING

    def resolve_transition(self, state, action):
        updated = replace(state, turns=state.turns + 1)
        if updated.turns >= updated.turn_limit:
            return TransitionOutcome(updated, ("turn_cap",))
        if action in DIRECTIONS:
            station = moved_station(updated.station, action)
            return TransitionOutcome(replace(updated, station=station), ("move_station",) if station != updated.station else ())
        if action == 5:
            return self.stamp(updated, updated.broad_cells(), "stamp_panel")

        x, y = decode_click(action)
        for index, box in enumerate(updated.swatch_boxes()):
            if contains(box, x, y):
                events = ("select_ink",) if index != updated.ink else ()
                return TransitionOutcome(replace(updated, ink=index), events)
        box = updated.detail_box()
        if box is not None and contains(box, x, y):
            return self.stamp(updated, (updated.fine_cell(),), "fine_stencil")
        return TransitionOutcome(updated, ())

    def stamp(self, state, cells, rule):
        if not cells:
            return TransitionOutcome(state, ())
        panel = list(state.panel)
        for cell in cells:
            panel[cell] = state.palette[state.ink]
        updated = replace(state, panel=tuple(panel))
        events = [rule]
        if self.is_goal(updated):
            if updated.panel != updated.target:
                events.append("masked_goal")
            events.append("match_pattern")
        return TransitionOutcome(updated, tuple(events))

    def validate_level(self, level):
        errors = []
        stencils = level["stencils"]
        stations = level["stencil_stations"]
        width, height = level["shape"]
        size = width * height
        checked = level.get("match_cells", list(range(size)))
        if len(level["initial"]) != size or len(level["target"]) != size:
            return ["Initial and reference panels must fit the declared board shape"]
        if len(stations) != len(stencils):
            return ["Each stencil requires a separate ring station"]
        if any(cell >= size for stencil in stencils for cell in stencil):
            return ["Broad-stencil cells must lie on the declared board"]
        if len(checked) == size and "match_cells" in level:
            return ["An explicit inspection mask must exclude at least one cell"]
        if any(cell >= size for cell in checked):
            return ["Inspected cells must lie on the declared board"]
        if "fine_cells" in level:
            fine = level["fine_cells"]
            if len(fine) != len(stencils) or not any(cell is not None for cell in fine) or any(
                cell is not None and (station % 2 != 0 or cell not in stencil)
                for station, cell, stencil in zip(stations, fine, stencils)
            ):
                errors.append("Fine tools must be installed within cardinal broad stencils")
        covered = {cell for stencil in stencils for cell in stencil}
        if any(
            level["initial"][cell] != level["target"][cell]
            and (cell not in covered or level["target"][cell] not in level["palette"])
            for cell in checked
        ):
            errors.append("Every required change must have a paintable cell and an available ink")
        return errors

    def exposed_rules(self, level):
        rules = ["turn_cap", "move_station", "select_ink", "stamp_panel", "match_pattern"]
        if "fine_cells" in level:
            rules.append("fine_stencil")
        if "match_cells" in level:
            rules.append("masked_goal")
        return tuple(rules)


def create_game():
    return Game()
