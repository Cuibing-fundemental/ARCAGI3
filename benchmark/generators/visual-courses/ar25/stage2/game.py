"""An independent relay-board model for generated mirror-puzzle lessons."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

from pipeline_new.game_base import (
    Action, GameStatus, JSONValue, LevelSpec, StateBase, TracedGameBase, TransitionOutcome,
    action_kind, decode_click, encode_click,
)

Point = tuple[int, int]
DIRECTIONS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


class Mirror(NamedTuple):
    orientation: str
    position: int
    movable: bool


class Piece(NamedTuple):
    pivot: Point
    shape: tuple[Point, ...]
    fixed: bool
    filter_mode: str
    spin_axis: str

    def footprint(self) -> set[Point]:
        ox, oy = self.pivot
        return {(ox + x, oy + y) for x, y in self.shape}


class Motion(NamedTuple):
    pivots: tuple[Point, ...]
    axes: tuple[int, ...]


@dataclass(frozen=True)
class RelayState(StateBase):
    width: int
    height: int
    pieces: tuple[Piece, ...]
    axes: tuple[Mirror, ...]
    goals: tuple[Point, ...]
    allowance: int
    budget: int
    controls: tuple[tuple[str, int], ...]
    selected: int
    undo_enabled: bool
    history: tuple[Motion, ...] = ()
    status: GameStatus = GameStatus.RUNNING

    def screen_geometry(self) -> tuple[int, int, int]:
        cell_size = 64 // max(self.width, self.height)
        left = (64 - cell_size * self.width) // 2
        top = (64 - cell_size * self.height) // 2
        return cell_size, left, top

    def inside(self, point: Point) -> bool:
        x, y = point
        return 0 <= x < self.width and 0 <= y < self.height

    def occupancy(self) -> set[Point]:
        return {point for piece in self.pieces for point in piece.footprint() if self.inside(point)}

    def reflections(self) -> set[Point]:
        projected = set()
        for piece in self.pieces:
            original = piece.footprint()
            orbit = set(original)
            for axis in self.axes:
                if piece.filter_mode not in {"both", axis.orientation}:
                    continue
                if axis.orientation == "vertical":
                    orbit |= {(2 * axis.position - x, y) for x, y in orbit}
                else:
                    orbit |= {(x, 2 * axis.position - y) for x, y in orbit}
            projected.update(orbit - original)
        return {point for point in projected - self.occupancy() if self.inside(point)}

    def to_json(self) -> JSONValue:
        return {
            "width": self.width,
            "height": self.height,
            "pieces": [{"pivot": list(p.pivot), "shape": [list(cell) for cell in p.shape],
                        "fixed": p.fixed, "filter": p.filter_mode, "spin_axis": p.spin_axis}
                       for p in self.pieces],
            "axes": [{"orientation": a.orientation, "position": a.position, "movable": a.movable}
                     for a in self.axes],
            "goals": [list(cell) for cell in self.goals],
            "allowance": self.allowance,
            "budget": self.budget,
            "controls": [list(item) for item in self.controls],
            "selected": self.selected,
            "undo_enabled": self.undo_enabled,
            "history": [{"pivots": [list(point) for point in motion.pivots], "axes": list(motion.axes)}
                        for motion in self.history],
            "status": self.status.value,
            "reflected": [list(cell) for cell in sorted(self.reflections())],
            "filter_modes": [piece.filter_mode for piece in self.pieces],
        }


class RelayGame(TracedGameBase[RelayState]):
    # Pivots, orientations, axes, selection, and allowance are bounded by the map.
    # Every saved nonwinning motion consumes allowance, so undo history is bounded too.
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level: LevelSpec, seed: int) -> RelayState:
        pieces = tuple(Piece(tuple(row["pivot"]), tuple(map(tuple, row["shape"])), row["fixed"],
                             row["filter"], row["spin_axis"]) for row in level["pieces"])
        axes = tuple(Mirror(row["orientation"], row["position"], row["movable"]) for row in level["axes"])
        controls = tuple(("piece", index) for index, piece in enumerate(pieces) if not piece.fixed)
        controls += tuple(("axis", index) for index, axis in enumerate(axes) if axis.movable)
        return RelayState(level["width"], level["height"], pieces, axes, tuple(map(tuple, level["goals"])),
                          level["budget"], level["budget"], controls, 0, level["undo"])

    def get_status(self, state: RelayState) -> GameStatus:
        return state.status

    def get_actions(self, state: RelayState) -> tuple[Action, ...]:
        if state.status is not GameStatus.RUNNING:
            return ()
        return ((1, 2, 3, 4) + ((5,) if len(state.controls) > 1 else ())
                + (6,) + ((7,) if state.undo_enabled else ()))

    @staticmethod
    @lru_cache(maxsize=512)
    def _click_targets(state: RelayState) -> dict[Point, int]:
        targets = {}
        piece_controls = []
        for control, (kind, index) in enumerate(state.controls):
            if kind == "piece":
                piece_controls.append((control, state.pieces[index]))
                continue
            axis = state.axes[index]
            cells = ((axis.position, y) for y in range(state.height)) if axis.orientation == "vertical" else (
                (x, axis.position) for x in range(state.width))
            for cell in cells:
                if cell not in targets or targets[cell] == state.selected:
                    targets[cell] = control

        priority = {"horizontal": 0, "vertical": 1, "both": 2}
        for control, piece in sorted(piece_controls, key=lambda row: (priority[row[1].filter_mode], -row[0])):
            for cell in piece.footprint():
                if state.inside(cell):
                    targets[cell] = control
        return targets

    def search_actions(self, state: RelayState) -> tuple[Action, ...]:
        available = self.get_actions(state)
        if 6 not in available:
            return available
        representatives = {state.selected: encode_click(0, 0)}
        size, left, top = state.screen_geometry()
        for (x, y), control in sorted(self._click_targets(state).items()):
            representatives.setdefault(control, encode_click(left + x * size + size // 2, top + y * size + size // 2))
        return tuple(action for action in available if action != 6) + tuple(representatives.values())

    @staticmethod
    def _charge(state: RelayState, events: tuple[str, ...]) -> TransitionOutcome[RelayState]:
        allowance = state.allowance - 1
        status = GameStatus.RUNNING if allowance else GameStatus.LOST
        return TransitionOutcome(replace(state, allowance=allowance, status=status), events + ("action_budget",))

    def resolve_transition(self, state: RelayState, action: Action) -> TransitionOutcome[RelayState]:
        kind = action_kind(action)
        if kind == 5:
            selected = (state.selected + 1) % len(state.controls)
            return self._charge(replace(state, selected=selected), ("select_object",))
        if kind == 6:
            x, y = decode_click(action)
            size, left, top = state.screen_geometry()
            target_cell = ((x - left) // size, (y - top) // size)
            selected = self._click_targets(state).get(target_cell, state.selected)
            if selected == state.selected:
                return TransitionOutcome(state, ())
            return TransitionOutcome(replace(state, selected=selected), ("select_object",))
        if kind == 7:
            if not state.history:
                return TransitionOutcome(state, ())
            snapshot = state.history[-1]
            pieces = tuple(piece._replace(pivot=pivot) for piece, pivot in zip(state.pieces, snapshot.pivots))
            axes = tuple(axis._replace(position=position) for axis, position in zip(state.axes, snapshot.axes))
            return TransitionOutcome(replace(state, pieces=pieces, axes=axes, history=state.history[:-1]),
                                     ("undo_motion",))

        dx, dy = DIRECTIONS[action]
        kind, index = state.controls[state.selected]
        pieces, axes = list(state.pieces), list(state.axes)
        if kind == "piece":
            piece = pieces[index]
            x, y = piece.pivot
            moved = piece._replace(pivot=(x + dx, y + dy))
            if not all(state.inside(point) for point in moved.footprint()):
                return TransitionOutcome(state, ())
            pieces[index] = moved
            events = ("translate",)
        else:
            axis = axes[index]
            delta, bound = (dx, state.width) if axis.orientation == "vertical" else (dy, state.height)
            if not delta:
                return self._check_goals(state, ())
            if not 0 <= axis.position + delta < bound:
                return TransitionOutcome(state, ())
            axes[index] = axis._replace(position=axis.position + delta)
            events = ("slide_axis",)

        old_axes = {axis.orientation: axis.position for axis in state.axes}
        new_axes = {axis.orientation: axis.position for axis in axes}
        spun = False
        for index, piece in enumerate(pieces):
            orientation = piece.spin_axis
            if orientation == "none":
                continue
            coordinate = 0 if orientation == "vertical" else 1
            previous = abs(state.pieces[index].pivot[coordinate] - old_axes[orientation])
            current = abs(piece.pivot[coordinate] - new_axes[orientation])
            if current != previous:
                pieces[index] = piece._replace(shape=tuple(sorted((y, -x) for x, y in piece.shape)))
                spun = True
        if spun:
            events += ("distance_spin",)

        history = state.history
        if state.undo_enabled:
            history += (Motion(tuple(piece.pivot for piece in state.pieces),
                               tuple(axis.position for axis in state.axes)),)
        revised = replace(state, pieces=tuple(pieces), axes=tuple(axes), history=history)
        resolved = self._check_goals(revised, events)
        if resolved.state.status is GameStatus.WON:
            return resolved
        return self._charge(revised, events)

    @staticmethod
    def _check_goals(state: RelayState, events: tuple[str, ...]) -> TransitionOutcome[RelayState]:
        if set(state.goals) <= state.occupancy() | state.reflections():
            return TransitionOutcome(replace(state, status=GameStatus.WON), events + ("cover_goals",))
        return TransitionOutcome(state, events)

    def validate_level(self, level: LevelSpec) -> list[str]:
        state = self.initial_game(level, 0)
        orientations = {axis.orientation for axis in state.axes}
        if len(orientations) != len(state.axes):
            return ["Use at most one axis of each orientation."]
        if not state.controls:
            return ["At least one piece or axis must be movable."]
        for axis in state.axes:
            bound = state.width if axis.orientation == "vertical" else state.height
            if not 0 <= axis.position < bound:
                return ["Axis position lies outside the board."]
        for piece in state.pieces:
            if not state.inside(piece.pivot) or not all(state.inside(point) for point in piece.footprint()):
                return ["Initial piece footprint lies outside the board."]
            if piece.spin_axis != "none" and piece.spin_axis not in orientations:
                return ["Every spinning piece needs its linked axis."]
            if piece.filter_mode != "both" and piece.filter_mode not in orientations:
                return ["A filtered piece needs the allowed axis orientation."]
        if not all(state.inside(point) for point in state.goals):
            return ["A goal lies outside the board."]
        if set(state.goals) <= state.occupancy() | state.reflections():
            return ["At least one goal must be uncovered initially."]
        return []

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        state = self.initial_game(level, 0)
        found = ["translate", "action_budget", "cover_goals"]
        if state.axes:
            found.append("reflection")
        if len(state.controls) > 1:
            found.append("select_object")
        if any(axis.movable for axis in state.axes):
            found.append("slide_axis")
        if any(piece.filter_mode != "both" for piece in state.pieces):
            found.append("axis_filter")
        if any(piece.spin_axis != "none" for piece in state.pieces):
            found.append("distance_spin")
        if state.undo_enabled:
            found.append("undo_motion")
        return tuple(found)


def create_game() -> RelayGame:
    return RelayGame()
