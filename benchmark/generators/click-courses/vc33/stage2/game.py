"""A pure volume-transfer puzzle for newly authored VC33 courses."""
from dataclasses import dataclass, replace

from pipeline_new.game_base import (GameStatus, StateBase, TracedGameBase, TransitionOutcome,
                                    decode_click, encode_click)


TOP = 9
PITCH = 4
BLANK_POINT = (0, 63)

CORE_RULES = ("select_control", "spend_step", "transfer_bounds", "transfer_volume",
              "match_goals", "exhaust_budget")


@dataclass(frozen=True)
class Column:
    anchor: int
    empty_capacity: int
    loaded_capacity: int


@dataclass(frozen=True)
class Control:
    kind: str
    first: int
    second: int
    depth: int | None = None


@dataclass(frozen=True)
class ScreenRect:
    left: int
    top: int
    right: int
    bottom: int

    def contains(self, x, y):
        return self.left <= x < self.right and self.top <= y < self.bottom

    def center(self):
        return (self.left + self.right - 1) // 2, (self.top + self.bottom - 1) // 2


def depth_y(depth):
    return TOP + PITCH * depth


def lane_centers(count):
    return tuple(8 + i * (44 // (count - 1)) for i in range(count))


@dataclass(frozen=True)
class Target:
    color: int
    depth: int
    lanes: tuple[int, ...]


@dataclass(frozen=True)
class State(StateBase):
    columns: tuple[Column, ...]
    lengths: tuple[int, ...]
    tokens: tuple[tuple[int, ...], ...]
    controls: tuple[Control, ...]
    targets: tuple[Target, ...]
    maximum_moves: int
    remaining_moves: int
    status: GameStatus

    def to_json(self):
        return {
            "columns": [[item.anchor, item.empty_capacity, item.loaded_capacity] for item in self.columns],
            "lengths": list(self.lengths),
            "surfaces": list(self.surfaces),
            "tokens": [list(group) for group in self.tokens],
            "controls": [[control.kind, control.first, control.second, control.depth] for control in self.controls],
            "targets": [[target.color, target.depth, list(target.lanes)] for target in self.targets],
            "maximum_moves": self.maximum_moves,
            "remaining_moves": self.remaining_moves,
            "status": self.status.value,
        }

    @property
    def surfaces(self):
        return tuple(column.anchor - length for column, length in zip(self.columns, self.lengths))

    @property
    def lane_centers(self):
        return lane_centers(len(self.columns))

    def depth_y(self, depth):
        return depth_y(depth)

    @property
    def control_rects(self):
        centers = self.lane_centers
        rectangles = []
        transfer_slot = 0
        for control in self.controls:
            if control.kind == "transfer":
                left = 1 + (transfer_slot % 4) * 16
                top = 49 + (transfer_slot // 4) * 7
                rectangles.append(ScreenRect(left, top, left + 14, top + 6))
                transfer_slot += 1
            else:
                first, second = sorted((centers[control.first], centers[control.second]))
                top = depth_y(control.depth)
                rectangles.append(ScreenRect(first + 6, top, second - 5, top + 3))
        return tuple(rectangles)

    def selected_control(self, x, y):
        for control, rect in zip(self.controls, self.control_rects):
            if rect.contains(x, y):
                return control
        return None

    def bridge_ready(self, control):
        surfaces = self.surfaces
        return surfaces[control.first] == surfaces[control.second] == control.depth


def goals_met(state):
    surfaces = state.surfaces
    return all(any(color == target.color and lane in target.lanes and surfaces[lane] == target.depth
                   for target in state.targets)
               for lane, group in enumerate(state.tokens) for color in group)


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        state = State(
            tuple(Column(row["anchor"], row["empty_capacity"], row["loaded_capacity"]) for row in level["columns"]),
            tuple(row["length"] for row in level["columns"]),
            tuple(tuple(row["tokens"]) for row in level["columns"]),
            tuple(Control(row["kind"], row["first"], row["second"], row.get("depth")) for row in level["controls"]),
            tuple(Target(row["color"], row["depth"], tuple(row["lanes"])) for row in level["targets"]),
            level["move_limit"], level["move_limit"], GameStatus.RUNNING,
        )
        return replace(state, status=GameStatus.WON) if goals_met(state) else state

    def get_actions(self, state):
        if state.status != GameStatus.RUNNING:
            return ()
        return (6,)

    def search_actions(self, state):
        if state.status != GameStatus.RUNNING:
            return ()
        center_points = tuple(encode_click(*rect.center()) for rect in state.control_rects)
        return center_points + (encode_click(*BLANK_POINT),)

    def resolve_transition(self, state, action):
        x, y = decode_click(action)
        control = state.selected_control(x, y)
        event = ["select_control", "spend_step"] if control else ["spend_step"]
        lengths, tokens = list(state.lengths), list(state.tokens)
        if control is not None:
            first, second = control.first, control.second
            if control.kind == "transfer":
                receiver = state.columns[second]
                capacity = receiver.loaded_capacity if tokens[second] else receiver.empty_capacity
                if lengths[first] == 0 or lengths[second] >= capacity:
                    event.append("transfer_bounds")
                else:
                    lengths[first] -= 1
                    lengths[second] += 1
                    event.append("transfer_volume")
            elif state.bridge_ready(control):
                tokens[first], tokens[second] = tokens[second], tokens[first]
                event.append("swap_tokens")
        next_state = replace(state, lengths=tuple(lengths), tokens=tuple(tokens),
                             remaining_moves=state.remaining_moves - 1)
        if goals_met(next_state):
            event.append("match_goals")
            next_state = replace(next_state, status=GameStatus.WON)
        elif next_state.remaining_moves == 0:
            event.append("exhaust_budget")
            next_state = replace(next_state, status=GameStatus.LOST)
        return TransitionOutcome(next_state, tuple(event))

    def get_status(self, state):
        return state.status

    def validate_level(self, level):
        columns = level["columns"]
        targets = level["targets"]
        if not any(column["tokens"] for column in columns):
            return ["At least one colored token is required"]
        if not any(control["kind"] == "transfer" for control in level["controls"]):
            return ["At least one directed transfer is required"]
        for column in columns:
            if not (0 <= column["loaded_capacity"] <= column["empty_capacity"] <= column["anchor"]):
                return ["Column capacities must be nonnegative and no larger than the anchor depth"]
            limit = column["loaded_capacity"] if column["tokens"] else column["empty_capacity"]
            if not 0 <= column["length"] <= limit:
                return ["Initial column length exceeds its clearance"]
        transfer_count = sum(control["kind"] == "transfer" for control in level["controls"])
        if transfer_count > 8:
            return ["There are at most eight visible transfer buttons in the controls panel"]
        bridge_locations = set()
        for control in level["controls"]:
            first, second = control["first"], control["second"]
            if not (0 <= first < len(columns) and 0 <= second < len(columns) and first != second):
                return ["Control endpoints must identify different existing lanes"]
            if control["kind"] == "bridge":
                if abs(first - second) != 1:
                    return ["The two bridge lanes must be adjacent"]
                depth = control["depth"]
                position = (min(first, second), depth)
                if position in bridge_locations:
                    return ["Bridges cannot overlap at the same position"]
                bridge_locations.add(position)
                for lane in (first, second):
                    column = columns[lane]
                    if not 0 <= column["anchor"] - depth <= column["loaded_capacity"]:
                        return ["A bridge must align at a depth that accommodates a carried token on either side"]
        colors = {color for column in columns for color in column["tokens"]}
        if colors - {target["color"] for target in targets}:
            return ["Every token color must have a matching target"]
        for target in targets:
            for lane in target["lanes"]:
                if not 0 <= lane < len(columns):
                    return ["Target markers must refer to existing lanes"]
                column = columns[lane]
                if not 0 <= column["anchor"] - target["depth"] <= column["loaded_capacity"]:
                    return ["A target must lie within the loaded carrier's reachable depth interval"]
        return []

    def exposed_rules(self, level):
        rules = CORE_RULES
        if any(control["kind"] == "bridge" for control in level["controls"]):
            return rules + ("swap_tokens",)
        return rules


def create_game():
    return Game()

