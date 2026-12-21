"""Coordinate-driven reservoir mechanics in an axial board geometry."""
from dataclasses import asdict, dataclass, replace

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


CORE_RULES = ("select_control", "spend_step", "transfer_bounds", "transfer_volume",
              "match_goals", "exhaust_budget")


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    def contains(self, x, y):
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height


@dataclass(frozen=True)
class Art:
    asset: str
    width: int
    height: int
    rotation: int
    layer: int


@dataclass(frozen=True)
class Wall:
    box: Box
    layer: int


@dataclass(frozen=True)
class Camera:
    x: int
    y: int
    width: int
    height: int
    background: int
    letter_box: int

    def to_grid(self, x, y):
        scale = min(64 // self.width, 64 // self.height)
        offset_x, offset_y = (64 - self.width * scale) // 2, (64 - self.height * scale) // 2
        gx, gy = (x - offset_x) // scale, (y - offset_y) // scale
        if 0 <= gx < self.width and 0 <= gy < self.height:
            return gx + self.x, gy + self.y
        return None

    def screen_center(self, box):
        scale = min(64 // self.width, 64 // self.height)
        offset_x, offset_y = (64 - self.width * scale) // 2, (64 - self.height * scale) // 2
        gx = (box.x - self.x) * scale + (box.width * scale - 1) // 2 + offset_x
        gy = (box.y - self.y) * scale + (box.height * scale - 1) // 2 + offset_y
        return gx, gy


@dataclass(frozen=True)
class Column:
    lane: int
    width: int
    anchor: int
    capacity: int
    loaded_capacity: int
    layer: int


@dataclass(frozen=True)
class Token:
    art: Art
    color: int
    carrier: int
    offset: int


@dataclass(frozen=True)
class Target:
    art: Art
    x: int
    y: int
    color: int
    carriers: tuple[int, ...]


@dataclass(frozen=True)
class Control:
    art: Art
    x: int
    y: int
    kind: str
    first: int
    second: int

    @property
    def box(self):
        return Box(self.x, self.y, self.art.width, self.art.height)


@dataclass(frozen=True)
class State(StateBase):
    camera: Camera
    walls: tuple[Wall, ...]
    gravity: tuple[int, int]
    columns: tuple[Column, ...]
    lengths: tuple[int, ...]
    tokens: tuple[Token, ...]
    targets: tuple[Target, ...]
    controls: tuple[Control, ...]
    move_limit: int
    remaining: int
    bridge_feedback: bool
    status: GameStatus

    def to_json(self):
        return {
            "camera": asdict(self.camera),
            "walls": [asdict(wall) for wall in self.walls],
            "gravity": list(self.gravity),
            "columns": [asdict(column) for column in self.columns],
            "lengths": list(self.lengths),
            "tokens": [asdict(token) for token in self.tokens],
            "targets": [{**asdict(target), "carriers": list(target.carriers)} for target in self.targets],
            "controls": [asdict(control) for control in self.controls],
            "move_limit": self.move_limit,
            "remaining": self.remaining,
            "bridge_feedback": self.bridge_feedback,
            "status": self.status.value,
        }

    @property
    def axis(self):
        return 0 if self.gravity[0] else 1

    @property
    def direction(self):
        return 1 if self.gravity[self.axis] > 0 else -1

    @property
    def quantum(self):
        return abs(self.gravity[self.axis])

    def xy(self, axial, cross):
        return (axial, cross) if self.axis == 0 else (cross, axial)

    def surface(self, index):
        return self.columns[index].anchor - self.direction * self.lengths[index]

    def column_box(self, index):
        column = self.columns[index]
        x, y = self.xy(min(self.surface(index), column.anchor), column.lane)
        width, height = self.xy(self.lengths[index], column.width)
        return Box(x, y, width, height)

    def token_position(self, token):
        width, height = token.art.width, token.art.height
        axial_size = (width, height)[self.axis]
        axial = self.surface(token.carrier) - axial_size if self.direction > 0 else self.surface(token.carrier)
        return self.xy(axial, self.columns[token.carrier].lane + token.offset)

    def centered_offset(self, token, carrier):
        transverse_size = (token.art.width, token.art.height)[1 - self.axis]
        return self.columns[carrier].width // 2 - transverse_size // 2

    def bridge_edge(self, control):
        start = (control.x, control.y)[self.axis]
        size = (control.art.width, control.art.height)[self.axis]
        return start + size if self.direction > 0 else start

    def bridge_ready(self, control):
        return self.surface(control.first) == self.surface(control.second) == self.bridge_edge(control)

    def selected_control(self, x, y):
        point = self.camera.to_grid(x, y)
        if point is None:
            return None
        return next((control for control in self.controls if control.box.contains(*point)), None)

    def goals_met(self):
        return all(any(target.color == token.color and token.carrier in target.carriers
                       and self.token_position(token)[self.axis] == (target.x, target.y)[self.axis]
                       for target in self.targets) for token in self.tokens)


def make_state(level):
    columns = tuple(Column(**{k: v for k, v in item.items() if k != "length"}) for item in level["columns"])
    tokens = tuple(Token(Art(**item["art"]), item["color"], item["carrier"], item["offset"])
                   for item in level["tokens"])
    targets = tuple(Target(Art(**item["art"]), item["x"], item["y"], item["color"], tuple(item["carriers"]))
                    for item in level["targets"])
    controls = tuple(Control(Art(**item["art"]), item["x"], item["y"], item["kind"], item["first"], item["second"])
                     for item in level["controls"])
    walls = tuple(Wall(Box(item["x"], item["y"], item["width"], item["height"]), item["layer"])
                  for item in level["walls"])
    limit = level["move_limit"]
    state = State(Camera(**level["camera"]), walls, tuple(level["gravity"]), columns,
                  tuple(item["length"] for item in level["columns"]), tokens, targets, controls,
                  limit, limit, False, GameStatus.RUNNING)
    return replace(state, status=GameStatus.WON) if state.goals_met() else state


def overlaps(left, right):
    return (left.x < right.x + right.width and right.x < left.x + left.width
            and left.y < right.y + right.height and right.y < left.y + left.height)


class Game(TracedGameBase[State]):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        return make_state(level)

    def get_actions(self, state):
        return (6,) if state.status == GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.status != GameStatus.RUNNING:
            return ()
        representatives = tuple(encode_click(*state.camera.screen_center(control.box)) for control in state.controls)
        if state.selected_control(0, 0) is None:
            return representatives + (encode_click(0, 0),)
        for y in range(64):
            for x in range(64):
                if state.selected_control(x, y) is None:
                    return representatives + (encode_click(x, y),)
        return representatives

    def resolve_transition(self, state, action):
        control = state.selected_control(*decode_click(action))
        events = ["select_control", "spend_step"] if control else ["spend_step"]
        lengths, tokens = list(state.lengths), state.tokens
        feedback = state.bridge_feedback
        if control is not None and control.kind == "transfer":
            first, second = control.first, control.second
            receiver = state.columns[second]
            loaded = any(token.carrier == second for token in tokens)
            capacity = receiver.loaded_capacity if loaded else receiver.capacity
            if lengths[first] < state.quantum or lengths[second] + state.quantum > capacity:
                events.append("transfer_bounds")
            else:
                lengths[first] -= state.quantum
                lengths[second] += state.quantum
                events.append("transfer_volume")
                feedback = True
        elif control is not None and state.bridge_ready(control):
            first, second = control.first, control.second
            routes = {first: second, second: first}
            tokens = tuple(replace(token, carrier=routes[token.carrier],
                                   offset=state.centered_offset(token, routes[token.carrier]))
                           if token.carrier in routes else token for token in tokens)
            events.append("swap_tokens")
            feedback = True
        next_state = replace(state, lengths=tuple(lengths), tokens=tokens, remaining=state.remaining - 1,
                             bridge_feedback=feedback)
        if next_state.goals_met():
            events.append("match_goals")
            next_state = replace(next_state, status=GameStatus.WON)
        elif next_state.remaining == 0:
            events.append("exhaust_budget")
            next_state = replace(next_state, status=GameStatus.LOST)
        return TransitionOutcome(next_state, tuple(events))

    def get_status(self, state):
        return state.status

    def validate_level(self, level):
        if sum(value != 0 for value in level["gravity"]) != 1:
            return ["Gravity must have exactly one nonzero component"]
        rows = level["columns"]
        if not any(control["kind"] == "transfer" for control in level["controls"]):
            return ["At least one transfer button is required"]
        if any(not 0 <= token["carrier"] < len(rows) for token in level["tokens"]):
            return ["Token carrier outside the column array"]
        if any(not 0 <= carrier < len(rows) for target in level["targets"] for carrier in target["carriers"]):
            return ["Target carrier outside the column array"]
        state = make_state(level)
        native = Box(state.camera.x, state.camera.y, state.camera.width, state.camera.height)
        for index, control in enumerate(state.controls):
            if not native.contains(control.x, control.y) or not native.contains(
                control.x + control.art.width - 1, control.y + control.art.height - 1
            ):
                return ["Control lies outside the native camera"]
            if any(overlaps(control.box, previous.box) for previous in state.controls[:index]):
                return ["Interactive controls must not overlap"]
            if not (0 <= control.first < len(rows) and 0 <= control.second < len(rows)
                    and control.first != control.second):
                return ["Control must refer to two different columns"]
            if control.kind == "bridge":
                first, second = sorted((state.columns[control.first], state.columns[control.second]), key=lambda row: row.lane)
                cross = (control.x, control.y)[1 - state.axis]
                width = (control.art.width, control.art.height)[1 - state.axis]
                if first.lane + first.width != cross or second.lane != cross + width:
                    return ["Bridge must fill the cross-axis gap between its two reservoirs"]
                for index in (control.first, control.second):
                    column = state.columns[index]
                    length = state.direction * (column.anchor - state.bridge_edge(control))
                    if not 0 <= length <= column.loaded_capacity or (length - state.lengths[index]) % state.quantum:
                        return ["Bridge must align at a reachable, token-safe axial position"]
        for index, column in enumerate(state.columns):
            if not 0 <= column.loaded_capacity <= column.capacity:
                return ["Loaded clearance cannot exceed empty clearance"]
            limit = column.loaded_capacity if any(token.carrier == index for token in state.tokens) else column.capacity
            if not 0 <= state.lengths[index] <= limit:
                return ["Initial column length exceeds clearance"]
        for target in state.targets:
            x, y = target.x, target.y
            backing = [wall.box for wall in state.walls if wall.box.contains(x, y)]
            if len(backing) != 1:
                return ["A target marker must be mounted on one visible wall"]
            wall = backing[0]
            cross = (wall.x, wall.y)[1 - state.axis]
            width = (wall.width, wall.height)[1 - state.axis]
            adjacent = {index for index, column in enumerate(state.columns)
                        if column.lane + column.width == cross or column.lane == cross + width}
            if set(target.carriers) != adjacent:
                return ["Target carriers must be the actual reservoirs beside its wall"]
        if {token.color for token in state.tokens} - {target.color for target in state.targets}:
            return ["Every token color needs a target of the same color"]
        return []

    def exposed_rules(self, level):
        if any(control["kind"] == "bridge" for control in level["controls"]):
            return CORE_RULES + ("swap_tokens",)
        return CORE_RULES


def create_game():
    return Game()

