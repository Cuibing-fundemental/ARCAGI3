"""State and click rules for an original two-circuit centroid puzzle."""
from dataclasses import dataclass, replace

from pipeline_new.game_base import (
    Action, GameStatus, JSONValue, LevelSpec, StateBase, TracedGameBase, TransitionOutcome,
    decode_click, encode_click,
)

Cell = tuple[int, int]


def board_position(pixel: int) -> int:
    return 8 + 12 * min(4, max(0, (pixel - 2) // 12))


@dataclass(frozen=True)
class Group:
    key: str
    handles: tuple[Cell, ...]
    target: Cell | None

    @property
    def body(self) -> Cell:
        return tuple(sum(axis) // len(self.handles) for axis in zip(*self.handles))


@dataclass(frozen=True)
class State(StateBase):
    groups: tuple[Group, ...]
    selected: tuple[int, int]
    anchors: tuple[Cell, ...]
    clicks_left: int
    snap: bool
    status: GameStatus = GameStatus.RUNNING

    def to_json(self) -> JSONValue:
        return {
            "groups": [{"key": group.key, "handles": [list(cell) for cell in group.handles],
                        "body": list(group.body), "target": list(group.target) if group.target else None}
                       for group in self.groups],
            "selected": list(self.selected), "anchors": [list(cell) for cell in self.anchors],
            "clicks_left": self.clicks_left, "snap": self.snap, "status": self.status.value,
        }


def handle_at(state: State, point: Cell) -> tuple[int, int] | None:
    radius = 0 if state.snap else 2
    x, y = point
    for group_index, group in enumerate(state.groups):
        for handle_index, (hx, hy) in enumerate(group.handles):
            if abs(x - hx) <= radius and abs(y - hy) <= radius:
                return group_index, handle_index
    return None


class Game(TracedGameBase[State]):
    coordinate_clicks = True
    search_actions_complete = True
    complete_finite_model = True

    def initial_game(self, level: LevelSpec, seed: int) -> State:
        groups = tuple(Group(group["key"], tuple(map(tuple, group["handles"])),
                             tuple(group["target"]) if group.get("target") else None)
                       for group in level["groups"])
        return State(groups, tuple(level.get("selected", (0, 0))), tuple(map(tuple, level["anchors"])),
                     level["action_limit"], level["snap"])

    def get_actions(self, state: State) -> tuple[Action, ...]:
        return (6,) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state: State) -> tuple[Action, ...]:
        if self.is_terminal(state):
            return ()
        representatives = {
            *((x, y) for group in state.groups for x, y in group.handles),
            *state.anchors,
        }
        # Every unusable position has the same effect. Store one representative.
        axis = range(8, 57, 12) if state.snap else range(64)
        blocked = next(((x, y) for y in axis for x in axis
                        if (x, y) not in representatives and handle_at(state, (x, y)) is None), None)
        if blocked is not None:
            representatives.add(blocked)
        return tuple(encode_click(x, y) for x, y in sorted(representatives, key=lambda cell: (cell[1], cell[0])))

    def get_status(self, state: State) -> GameStatus:
        return state.status

    def resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]:
        x, y = decode_click(action)
        if self.is_terminal(state):
            raise ValueError("The puzzle has ended")
        left = state.clicks_left - 1
        if left == 0:
            return TransitionOutcome(replace(state, clicks_left=0, status=GameStatus.LOST), ("click_cost",))
        state = replace(state, clicks_left=left)
        point = (board_position(x), board_position(y)) if state.snap else (x, y)
        selected = handle_at(state, point)
        if selected is not None:
            return TransitionOutcome(replace(state, selected=selected), ("click_cost", "select"))
        if point not in state.anchors:
            return TransitionOutcome(state, ("click_cost", "blocked"))

        group_index, handle_index = state.selected
        groups = list(state.groups)
        group = groups[group_index]
        handles = list(group.handles)
        handles[handle_index] = point
        groups[group_index] = replace(group, handles=tuple(handles))
        goals = tuple(group for group in groups if group.target is not None)
        events = ("click_cost", "place", "centroid")
        if goals and all(group.body == group.target for group in goals):
            return TransitionOutcome(replace(state, groups=tuple(groups), status=GameStatus.WON),
                                     (*events, "align_circuits"))
        return TransitionOutcome(replace(state, groups=tuple(groups)), events)

    def validate_level(self, level: LevelSpec) -> list[str]:
        state = self.initial_game(level, 0)
        handles = [point for group in state.groups for point in group.handles]
        points = [*state.anchors, *handles, *(group.target for group in state.groups if group.target)]
        if any(not 0 <= axis < 64 for point in points for axis in point):
            return ["All positions must lie in the 64-by-64 camera"]
        if len(set(handles)) != len(handles):
            return ["Anchor handles must occupy distinct positions"]
        if state.snap and (set(handles) - set(state.anchors) or
                           any(point != tuple(map(board_position, point)) for point in state.anchors)):
            return ["Playable handles and destinations need available board posts"]
        if state.clicks_left < 2:
            return ["A level must allow at least one placement before expiration"]
        if state.snap and not any(group.target != group.body for group in state.groups):
            return ["A playable initial board needs an unaligned circuit"]
        return []

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        rules = ("click_cost", "select", "blocked", "place", "centroid")
        if any(group.get("target") is not None for group in level["groups"]):
            return (*rules, "align_circuits")
        return rules


def create_game() -> Game:
    return Game()

