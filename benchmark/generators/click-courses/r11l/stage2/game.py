"""Pure 5-by-5 centroid and pigment puzzle with native ARC click actions."""
from dataclasses import dataclass, replace
from typing import NamedTuple

from pipeline_new.game_base import (
    Action, GameStatus, JSONValue, LevelSpec, StateBase, TracedGameBase, TransitionOutcome,
    decode_click, encode_click,
)

GRID_SIZE = 5
CELL_SIZE = 12
GRID_OFFSET = 2
Cell = tuple[int, int]
CORE_RULES = ("action_limit", "select_handle", "move_handle", "centroid", "complete_docks")


def snap_coordinate(coordinate: int) -> int:
    return min(GRID_SIZE - 1, max(0, (coordinate - GRID_OFFSET) // CELL_SIZE))


def click_cell(action: Action) -> Cell:
    x, y = decode_click(action)
    return snap_coordinate(x), snap_coordinate(y)


def click_at(cell: Cell) -> Action:
    x, y = cell
    center = GRID_OFFSET + CELL_SIZE // 2
    return encode_click(center + x * CELL_SIZE, center + y * CELL_SIZE)


CELL_CLICKS = tuple(click_at((x, y)) for y in range(GRID_SIZE) for x in range(GRID_SIZE))


class Group(NamedTuple):
    key: str
    handles: tuple[Cell, ...]
    paintable: bool
    paint: tuple[int, ...]

    @property
    def center(self) -> Cell:
        total_x = sum(x for x, _ in self.handles)
        total_y = sum(y for _, y in self.handles)
        return total_x // len(self.handles), total_y // len(self.handles)


class Dock(NamedTuple):
    cell: Cell
    key: str | None
    colors: tuple[int, ...]


class Pigment(NamedTuple):
    cell: Cell
    slots: tuple[int, ...]


@dataclass(frozen=True)
class State(StateBase):
    groups: tuple[Group, ...]
    docks: tuple[Dock, ...]
    pigment: tuple[Pigment, ...]
    walls: tuple[Cell, ...]
    hazards: tuple[Cell, ...]
    selected: tuple[int, int]
    actions_left: int
    strikes: int
    strike_limit: int
    terminal: GameStatus = GameStatus.RUNNING

    @property
    def matches(self) -> tuple[bool, ...]:
        return tuple(dock_matches(dock, self.groups) for dock in self.docks)

    def to_json(self) -> JSONValue:
        return {
            "groups": [{"key": group.key, "handles": [list(cell) for cell in group.handles],
                        "paintable": group.paintable, "paint": list(group.paint), "center": list(group.center)}
                       for group in self.groups],
            "docks": [{"cell": list(dock.cell), "key": dock.key, "colors": list(dock.colors)}
                      for dock in self.docks],
            "pigment": [{"cell": list(patch.cell), "slots": list(patch.slots)} for patch in self.pigment],
            "walls": [list(cell) for cell in self.walls],
            "hazards": [list(cell) for cell in self.hazards],
            "selected": list(self.selected),
            "actions_left": self.actions_left,
            "strikes": self.strikes,
            "strike_limit": self.strike_limit,
            "dock_count": len(self.docks),
            "matches": list(self.matches),
            "status": self.terminal.value,
        }


def dock_matches(dock: Dock, groups: tuple[Group, ...]) -> bool:
    for group in groups:
        if group.center != dock.cell:
            continue
        if dock.key is not None:
            if group.key == dock.key:
                return True
        elif group.paintable and {color for color in group.paint if color} == set(dock.colors):
            return True
    return False


def selected_near_origin(groups: tuple[Group, ...]) -> tuple[int, int]:
    choices = [(x * x + y * y, group_index, handle_index)
               for group_index, group in enumerate(groups)
               for handle_index, (x, y) in enumerate(group.handles)]
    _, group_index, handle_index = min(choices)
    return group_index, handle_index


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level: LevelSpec, seed: int) -> State:
        groups = tuple(Group(row["key"], tuple(map(tuple, row["handles"])),
                             row["paintable"], tuple(row["paint"])) for row in level["groups"])
        docks = tuple(Dock(tuple(row["cell"]), row.get("key"), tuple(row.get("colors", ())))
                      for row in level["docks"])
        pigment = tuple(Pigment(tuple(row["cell"]), tuple(row["slots"])) for row in level["pigment"])
        return State(groups, docks, pigment, tuple(map(tuple, level["walls"])),
                     tuple(map(tuple, level["hazards"])), selected_near_origin(groups),
                     level["action_limit"], 0, level["strike_limit"])

    def get_actions(self, state: State) -> tuple[Action, ...]:
        return (6,) if state.terminal is GameStatus.RUNNING else ()

    def search_actions(self, state: State) -> tuple[Action, ...]:
        return CELL_CLICKS if state.terminal is GameStatus.RUNNING else ()

    def get_status(self, state: State) -> GameStatus:
        return state.terminal

    def resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]:
        if state.terminal is not GameStatus.RUNNING:
            raise ValueError("Cannot click after the puzzle ends")
        target = click_cell(action)
        remaining = state.actions_left - 1
        events = ["action_limit"]
        if remaining == 0:
            return TransitionOutcome(replace(state, actions_left=0, terminal=GameStatus.LOST), tuple(events))
        state = replace(state, actions_left=remaining)

        for group_index, group in enumerate(state.groups):
            if target in group.handles:
                selected = group_index, group.handles.index(target)
                return TransitionOutcome(replace(state, selected=selected), (*events, "select_handle"))
        if target in state.walls:
            return TransitionOutcome(state, (*events, "block_destination"))

        group_index, handle_index = state.selected
        group = state.groups[group_index]
        handles = list(group.handles)
        handles[handle_index] = target
        groups = list(state.groups)
        groups[group_index] = group._replace(handles=tuple(handles))
        events.extend(("move_handle", "centroid"))

        unconsumed = []
        for patch in state.pigment:
            for index, candidate in enumerate(groups):
                if candidate.paintable and candidate.center == patch.cell:
                    paint = tuple(incoming or current for incoming, current in zip(patch.slots, candidate.paint))
                    groups[index] = candidate._replace(paint=paint)
                    if "apply_pigment" not in events:
                        events.append("apply_pigment")
                    break
            else:
                unconsumed.append(patch)
        pigment = tuple(unconsumed)

        if any(candidate.center in state.hazards for candidate in groups):
            strikes = state.strikes + 1
            terminal = GameStatus.LOST if strikes >= state.strike_limit else GameStatus.RUNNING
            if terminal is GameStatus.RUNNING:
                groups[group_index] = groups[group_index]._replace(handles=group.handles)
            return TransitionOutcome(replace(state, groups=tuple(groups), pigment=pigment,
                                             strikes=strikes, terminal=terminal),
                                     (*events, "hazard_recoil"))

        result = replace(state, groups=tuple(groups), pigment=pigment)
        matches = result.matches
        for keyed, event in ((True, "fixed_dock"), (False, "palette_dock")):
            if any(match and (dock.key is not None) == keyed for dock, match in zip(state.docks, matches)):
                events.append(event)
        if all(matches):
            events.append("complete_docks")
            result = replace(result, terminal=GameStatus.WON)
        return TransitionOutcome(result, tuple(events))

    def validate_level(self, level: LevelSpec) -> list[str]:
        state = self.initial_game(level, 0)
        errors = []
        keys = {group.key for group in state.groups}
        handles = tuple(cell for group in state.groups for cell in group.handles)
        cells = (*handles, *state.walls, *state.hazards, *(dock.cell for dock in state.docks),
                 *(patch.cell for patch in state.pigment))
        if any(not 0 <= x < GRID_SIZE or not 0 <= y < GRID_SIZE for x, y in cells):
            errors.append("All entities must occupy a cell in the 5-by-5 board")
        if len(keys) != len(state.groups):
            errors.append("Group keys must be unique")
        if len(set(handles)) != len(handles) or set(handles) & set(state.walls):
            errors.append("Initial handles must occupy distinct nonwall cells")
        if any(group.center in state.hazards for group in state.groups):
            errors.append("A body cannot start touching a hazard")
        if any(dock.key is not None and dock.key not in keys for dock in state.docks):
            errors.append("A keyed dock needs a matching body")
        if (state.pigment or any(dock.key is None for dock in state.docks)) and not any(
                group.paintable for group in state.groups):
            errors.append("Pigment and palette docks need a paintable body")
        if any(not any(patch.slots) for patch in state.pigment):
            errors.append("Every pigment patch needs a positive paint slot")
        if len({patch.cell for patch in state.pigment}) != len(state.pigment):
            errors.append("Pigment patches must occupy distinct cells")
        if len({dock.cell for dock in state.docks}) != len(state.docks):
            errors.append("Docks must occupy distinct cells")
        if all(state.matches):
            errors.append("At least one dock must be unsatisfied at the start")
        if any(dock.cell in state.hazards for dock in state.docks):
            errors.append("A required dock cannot overlap a hazard")
        return errors

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        rules = list(CORE_RULES)
        if level["walls"]:
            rules.append("block_destination")
        if any("key" in dock for dock in level["docks"]):
            rules.append("fixed_dock")
        if level["pigment"]:
            rules.append("apply_pigment")
        if level["hazards"]:
            rules.append("hazard_recoil")
        if any("colors" in dock for dock in level["docks"]):
            rules.append("palette_dock")
        if len(level["docks"]) >= 2:
            rules.append("simultaneous_docks")
        return tuple(rules)


def create_game() -> Game:
    return Game()

