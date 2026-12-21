"""Pure rail puzzle implementing centroid control, paint, and keyed/palette docks."""
from dataclasses import dataclass, replace
from typing import NamedTuple

from pipeline_new.game_base import (
    Action, GameStatus, JSONValue, LevelSpec, StateBase, TracedGameBase, TransitionOutcome,
)

LEFT, RIGHT, NEXT = 3, 4, 5
CORE_RULES = ("action_limit", "select_handle", "move_handle", "centroid", "complete_docks")


class Group(NamedTuple):
    key: str
    row: int
    handles: tuple[int, ...]
    paintable: bool
    paint: tuple[int, ...]

    @property
    def center(self) -> int:
        return sum(self.handles) // len(self.handles)


class Dock(NamedTuple):
    row: int
    x: int
    key: str | None
    colors: tuple[int, ...]


class Pigment(NamedTuple):
    row: int
    x: int
    slots: tuple[int, ...]


@dataclass(frozen=True)
class State(StateBase):
    width: int
    groups: tuple[Group, ...]
    docks: tuple[Dock, ...]
    pigment: tuple[Pigment, ...]
    walls: tuple[tuple[int, int], ...]
    hazards: tuple[tuple[int, int], ...]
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
            "width": self.width,
            "groups": [{"key": group.key, "row": group.row, "handles": list(group.handles),
                        "paintable": group.paintable, "paint": list(group.paint), "center": group.center}
                       for group in self.groups],
            "docks": [{"row": dock.row, "x": dock.x, "key": dock.key, "colors": list(dock.colors)}
                      for dock in self.docks],
            "pigment": [{"row": patch.row, "x": patch.x, "slots": list(patch.slots)} for patch in self.pigment],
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
        if (group.row, group.center) != (dock.row, dock.x):
            continue
        if dock.key is not None:
            if group.key == dock.key:
                return True
        elif group.paintable and {color for color in group.paint if color} == set(dock.colors):
            return True
    return False


class Game(TracedGameBase[State]):
    complete_finite_model = True

    def initial_game(self, level: LevelSpec, seed: int) -> State:
        groups = tuple(Group(row["key"], row["row"], tuple(row["handles"]),
                             row["paintable"], tuple(row["paint"])) for row in level["groups"])
        docks = tuple(Dock(row["row"], row["x"], row.get("key"), tuple(row.get("colors", ())))
                      for row in level["docks"])
        pigment = tuple(Pigment(row["row"], row["x"], tuple(row["slots"])) for row in level["pigment"])
        return State(level["width"], groups, docks, pigment,
                     tuple(map(tuple, level["walls"])), tuple(map(tuple, level["hazards"])),
                     (0, 0), level["action_limit"], 0, level["strike_limit"])

    def get_actions(self, state: State) -> tuple[Action, ...]:
        return (LEFT, RIGHT, NEXT) if state.terminal is GameStatus.RUNNING else ()

    def get_status(self, state: State) -> GameStatus:
        return state.terminal

    def resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]:
        if action not in self.get_actions(state):
            raise ValueError("Expected an available rail action")
        remaining = state.actions_left - 1
        events = ["action_limit"]
        if remaining == 0:
            return TransitionOutcome(replace(state, actions_left=0, terminal=GameStatus.LOST), tuple(events))
        state = replace(state, actions_left=remaining)
        group_index, handle_index = state.selected
        group = state.groups[group_index]
        if action == NEXT:
            handle_index += 1
            if handle_index == len(group.handles):
                group_index = (group_index + 1) % len(state.groups)
                handle_index = 0
            return TransitionOutcome(replace(state, selected=(group_index, handle_index)),
                                     (*events, "select_handle"))

        target = group.handles[handle_index] + (-1 if action == LEFT else 1)
        if not (0 <= target < state.width) or (group.row, target) in state.walls:
            return TransitionOutcome(state, (*events, "block_destination"))

        handles = list(group.handles)
        handles[handle_index] = target
        groups = list(state.groups)
        groups[group_index] = group._replace(handles=tuple(handles))
        events.extend(("move_handle", "centroid"))

        unconsumed = []
        for patch in state.pigment:
            for index, candidate in enumerate(groups):
                if candidate.paintable and (candidate.row, candidate.center) == (patch.row, patch.x):
                    paint = tuple(incoming or current for incoming, current in zip(patch.slots, candidate.paint))
                    groups[index] = candidate._replace(paint=paint)
                    if "apply_pigment" not in events:
                        events.append("apply_pigment")
                    break
            else:
                unconsumed.append(patch)
        pigment = tuple(unconsumed)
        if any((candidate.row, candidate.center) in state.hazards for candidate in groups):
            strikes = state.strikes + 1
            terminal = GameStatus.LOST if strikes >= state.strike_limit else GameStatus.RUNNING
            if terminal is GameStatus.RUNNING:
                groups[group_index] = groups[group_index]._replace(handles=group.handles)
            return TransitionOutcome(replace(state, groups=tuple(groups), pigment=pigment,
                                             strikes=strikes, terminal=terminal),
                                     (*events, "hazard_recoil"))

        result = replace(state, groups=tuple(groups), pigment=pigment)
        matches = result.matches
        for dock_id, event in ((True, "fixed_dock"), (False, "palette_dock")):
            if any(is_match and not old_match and (dock.key is not None) == dock_id
                   for dock, is_match, old_match in zip(state.docks, matches, state.matches)):
                events.append(event)
        if all(matches):
            events.append("complete_docks")
            result = replace(result, terminal=GameStatus.WON)
        return TransitionOutcome(result, tuple(events))

    def validate_level(self, level: LevelSpec) -> list[str]:
        state = self.initial_game(level, 0)
        errors = []
        rows = {group.row for group in state.groups}
        keys = {group.key: group.row for group in state.groups}
        paintable_rows = {group.row for group in state.groups if group.paintable}
        if len(rows) != len(state.groups) or len(keys) != len(state.groups):
            errors.append("Each group must have a unique key and a separate rail row")
        all_cells = (*state.walls, *state.hazards, *((p.row, p.x) for p in state.pigment),
                     *((d.row, d.x) for d in state.docks))
        if any(row not in rows or not 0 <= x < state.width for row, x in all_cells):
            errors.append("All board objects must occupy a defined rail and column")
        if any(not 0 <= x < state.width or (group.row, x) in state.walls
               for group in state.groups for x in group.handles):
            errors.append("Handles must start in bounds and outside walls")
        if any((group.row, group.center) in state.hazards for group in state.groups):
            errors.append("A body cannot start touching a hazard")
        if any(dock.key is not None and keys.get(dock.key) != dock.row for dock in state.docks):
            errors.append("A keyed dock must match the key and row of a body")
        if any(dock.key is None and dock.row not in paintable_rows for dock in state.docks):
            errors.append("A palette dock needs a paintable body on its rail")
        if any(patch.row not in paintable_rows or not any(patch.slots) for patch in state.pigment):
            errors.append("A pigment patch must have a positive slot and a paintable body on its rail")
        if len({(dock.row, dock.x) for dock in state.docks}) != len(state.docks):
            errors.append("Docks must be unique within their rail")
        if all(state.matches):
            errors.append("At least one dock must be unsatisfied at the start")
        if any((dock.row, dock.x) in state.hazards for dock in state.docks):
            errors.append("A required dock cannot overlap a hazard")
        return errors

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        rules = list(CORE_RULES)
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

