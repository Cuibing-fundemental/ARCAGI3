"""Finite, engine-independent routing model for the spill puzzles."""
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
RULES = ("select_baffle", "move_baffle", "spend_move", "release_spill",
         "collect_all", "recover_attempt", "end_attempts", "rotate_view",
         "turn_channel", "moving_outlet")
MOVABLE = ("bar", "outlet_bar", "bend_left", "bend_right")


def plus(point, delta):
    return point[0] + delta[0], point[1] + delta[1]


def turn(vector, turns):
    x, y = vector
    for _ in range(turns % 4):
        x, y = y, -x
    return x, y


def screen_turn(point, turns):
    x, y = point
    for _ in range(turns % 4):
        x, y = y, 63 - x
    return x, y


@dataclass(frozen=True)
class Part:
    kind: str
    x: int
    y: int
    width: int
    height: int
    rotation: int = 0

    def grid_pixels(self):
        if self.kind == "cup":
            pattern = ((11, -1, 11), (11, 11, 11))
        elif self.kind in ("bend_left", "bend_right"):
            row = (15, -1) if self.kind == "bend_left" else (-1, 15)
            pattern = (row, (15, 15))
        elif self.kind == "frame":
            n = self.width
            pattern = ((1,) * n, *((1, *([-1] * (n - 2)), 1),) * (n - 2), (1,) * n)
        else:
            color = {"bar": 8, "outlet_bar": 8, "source": 4, "droplet": 6, "drain": 1}[self.kind]
            pattern = tuple((color,) * self.width for _ in range(self.height))
            if self.kind == "outlet_bar":
                aperture = self.width // 2
                pattern = ((8,) * aperture + (4,) + (8,) * (self.width - aperture - 1),)
        return pattern

    @property
    def dimensions(self):
        return (self.height, self.width) if self.rotation % 2 else (self.width, self.height)

    def bounding_has(self, point):
        width, height = self.dimensions
        return self.x <= point[0] < self.x + width and self.y <= point[1] < self.y + height

    def cells(self, wanted=None):
        result = set()
        for y, row in enumerate(self.grid_pixels()):
            for x, color in enumerate(row):
                if color < 0 or wanted is not None and wanted != color:
                    continue
                point = (x, y)
                width, height = self.width, self.height
                for _ in range(self.rotation):
                    point = (point[1], width - 1 - point[0])
                    width, height = height, width
                result.add(plus((self.x, self.y), point))
        return result


@dataclass(frozen=True)
class Board:
    key: str
    size: int
    turns: int
    moves: int
    retakes: int
    parts: tuple[Part, ...]
    movers: tuple[int, ...]


@lru_cache(maxsize=128)
def parse_board(raw):
    spec = json.loads(raw)
    parts = tuple(Part(**part) for part in spec["parts"])
    movers = tuple(index for index, part in enumerate(parts) if part.kind in MOVABLE)
    return Board(hashlib.sha256(raw.encode()).hexdigest(), spec["size"], spec["turns"],
                 spec["moves"], spec["retakes"], parts, movers)


@dataclass(frozen=True)
class State(StateBase):
    board: Board
    positions: tuple[tuple[int, int], ...]
    selected: int | None
    remaining: int
    failed: int = 0
    status: GameStatus = GameStatus.RUNNING
    wet: tuple[tuple[int, int], ...] = ()
    filled: tuple[int, ...] = ()

    def to_json(self):
        return {"board": self.board.key, "positions": [list(point) for point in self.positions],
                "selected": self.selected, "remaining": self.remaining, "failed": self.failed,
                "status": self.status.value, "wet": [list(point) for point in self.wet],
                "filled": list(self.filled)}

    def scene(self):
        parts = list(self.board.parts)
        for mover, point in zip(self.board.movers, self.positions):
            parts[mover] = replace(parts[mover], x=point[0], y=point[1])
        return tuple(parts)


def initial_selection(positions):
    return min(range(len(positions)), key=lambda index: sum(axis * axis for axis in positions[index]))


def click_cell(board, x, y):
    x, y = screen_turn((x, y), -board.turns)
    scale = 64 // board.size
    pad = (64 - scale * board.size) // 2
    x, y = (x - pad) // scale, (y - pad) // scale
    return (x, y) if 0 <= x < board.size and 0 <= y < board.size else None


def click_target(state, x, y, scene):
    point = click_cell(state.board, x, y)
    if point is None:
        return None
    return next((index for index, part_id in enumerate(state.board.movers)
                 if scene[part_id].bounding_has(point)), None)


def move_piece(state, delta, scene):
    if state.selected is None:
        return state.positions
    identifier = state.board.movers[state.selected]
    part = scene[identifier]
    x, y = plus((part.x, part.y), delta)
    width, height = part.dimensions
    if x < 0 or x + width > state.board.size or y < 3 or y + height > state.board.size:
        return state.positions
    moved = replace(part, x=x, y=y)
    footprint = moved.cells()
    for other in scene:
        if other.kind == "cup":
            ow, oh = other.dimensions
            if x < other.x + ow + 1 and x + width > other.x - 1 and y < other.y + oh + 1 and y + height > other.y - 1:
                return state.positions
        if other.kind not in MOVABLE and footprint & other.cells():
            return state.positions
    return state.positions[:state.selected] + ((x, y),) + state.positions[state.selected + 1:]


@lru_cache(maxsize=2048)
def spill(scene, board_size):
    """Resolve the finite spill at cell granularity, including both flank branches."""
    physical = {}
    cups = set()
    starts = []
    outlets = set()
    for index, part in enumerate(scene):
        for point in part.cells():
            physical.setdefault(point, (part.kind, index))
        if part.kind == "cup":
            cups.add(index)
        if part.kind == "droplet":
            starts.append((part.x, part.y))
        if part.kind in ("source", "outlet_bar"):
            outlets.update(part.cells(4))

    down = (0, 1)
    wet = set(starts)
    queue = [(point, down) for point in starts]
    for point in sorted(outlets):
        below = plus(point, down)
        if below not in physical:
            wet.add(below)
            queue.append((below, down))
    visited = set()
    filled = set()
    drained = False
    def occupy(point):
        if point in wet:
            return ("droplet", -1)
        return physical.get(point)

    def flow(point, direction):
        if 0 <= point[0] < board_size and 0 <= point[1] < board_size:
            wet.add(point)
            queue.append((point, direction))

    for point, direction in queue:
        if (point, direction) in visited:
            continue
        visited.add((point, direction))
        ahead = plus(point, direction)
        obstacle = occupy(ahead)
        if obstacle is None or obstacle[0] == "droplet":
            flow(ahead, direction)
            continue
        kind, index = obstacle
        sides = (turn(direction, 1), turn(direction, -1))
        left, right = (plus(point, side) for side in sides)
        left_contact, right_contact = (occupy(plus(ahead, side)) for side in sides)
        if kind == "cup" and left_contact == obstacle and right_contact == obstacle:
            filled.add(index)
            continue
        if kind == "drain":
            drained = True
            continue
        if kind.startswith("bend_"):
            if left_contact == obstacle and right_contact is None and occupy(left) is None:
                flow(left, sides[0])
            if right_contact == obstacle and left_contact is None:
                if occupy(right) is None:
                    flow(right, sides[1])
                continue
        if kind in (*MOVABLE, "cup"):
            for side_position in (left, right):
                if occupy(side_position) is None:
                    flow(side_position, direction)
    return tuple(sorted(wet)), tuple(sorted(filled)), not drained and filled == cups


class SpillGame(TracedGameBase[State]):
    coordinate_clicks = True
    search_actions_complete = True
    complete_finite_model = True

    def initial_game(self, level, seed):
        relevant = {key: level[key] for key in ("size", "turns", "moves", "retakes", "parts")}
        board = parse_board(json.dumps(relevant, sort_keys=True, separators=(",", ":")))
        positions = tuple((board.parts[index].x, board.parts[index].y) for index in board.movers)
        return State(board, positions, initial_selection(positions), board.moves)

    def get_actions(self, state):
        return (1, 2, 3, 4, 5, 6) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.status is not GameStatus.RUNNING:
            return ()
        scene = state.scene()
        representatives = {}
        scale = 64 // state.board.size
        pad = (64 - scale * state.board.size) // 2
        if pad:
            x, y = screen_turn((0, 0), state.board.turns)
            representatives[None] = encode_click(x, y)
        for part_id in state.board.movers:
            part = scene[part_id]
            width, height = part.dimensions
            for y in range(part.y, part.y + height):
                for x in range(part.x, part.x + width):
                    px, py = screen_turn((pad + x * scale, pad + y * scale), state.board.turns)
                    target = click_target(state, px, py, scene)
                    representatives.setdefault(target, encode_click(px, py))
        if None not in representatives:
            # A visible non-piece cell covers every missed click on the board.
            for y in range(state.board.size):
                for x in range(state.board.size):
                    px, py = screen_turn((pad + x * scale, pad + y * scale), state.board.turns)
                    if click_target(state, px, py, scene) is None:
                        representatives[None] = encode_click(px, py)
                        break
                if None in representatives:
                    break
        return (1, 2, 3, 4, 5, *representatives.values())

    def resolve_transition(self, state, action):
        scene = state.scene()
        remaining = max(0, state.remaining - 1)
        events = ["spend_move"] if state.remaining else []
        if action <= 4:
            displayed_delta = DIRECTIONS[action - 1]
            delta = turn(displayed_delta, -state.board.turns)
            positions = move_piece(state, delta, scene)
            if state.board.turns:
                events.append("rotate_view")
            if positions != state.positions:
                events.append("move_baffle")
            return TransitionOutcome(replace(state, positions=positions, remaining=remaining), tuple(events))
        if action != 5:
            selected = click_target(state, *decode_click(action), scene)
            if selected is not None:
                events.append("select_baffle")
                state = replace(state, selected=selected)
            return TransitionOutcome(replace(state, remaining=remaining), tuple(events))
        events.append("release_spill")
        if state.failed >= state.board.retakes:
            events.append("end_attempts")
            return TransitionOutcome(replace(state, remaining=remaining, status=GameStatus.LOST), tuple(events))
        wet, filled, won = spill(scene, state.board.size)
        if won:
            events.append("collect_all")
            return TransitionOutcome(replace(state, remaining=remaining, selected=None,
                                             status=GameStatus.WON, wet=wet, filled=filled), tuple(events))
        events.append("recover_attempt")
        status = GameStatus.RUNNING if remaining else GameStatus.LOST
        if status is GameStatus.LOST:
            events.append("end_attempts")
        return TransitionOutcome(replace(state, remaining=remaining, status=status,
                                         failed=state.failed + 1,
                                         selected=initial_selection(state.positions)), tuple(events))

    def get_status(self, state):
        return state.status

    def validate_level(self, level):
        parts = tuple(Part(**part) for part in level["parts"])
        size = level["size"]
        types = {part.kind for part in parts}
        if not {"source", "cup", "droplet", "drain", "frame"} <= types or not types.intersection(MOVABLE):
            return ["The board needs an outlet, a starting droplet, cup, drain, border and movable baffle"]
        for part in parts:
            width, height = part.dimensions
            if part.kind == "frame":
                if (part.x, part.y, part.width, part.height, part.rotation) != (-1, -1, size + 2, size + 2, 0):
                    return ["Border must enclose the native board"]
            elif part.kind == "drain":
                if (not -1 <= part.x < size or not -1 <= part.y < size
                        or min(width, height) != 1):
                    return ["Drain must be a straight edge strip"]
            elif part.x < 0 or part.y < 0 or part.x + width > size or part.y + height > size:
                return ["Visible part outside the native board"]
            elif part.kind == "cup" and (part.width, part.height) != (3, 2):
                return ["Cup footprint must have a three-cell opening and two-cell depth"]
            elif part.kind in ("bend_left", "bend_right") and (part.width, part.height) != (2, 2):
                return ["Turning tiles must be square, with one missing corner"]
        return []

    def exposed_rules(self, level):
        rules = RULES[:7]
        if level["turns"]:
            rules += ("rotate_view",)
        return rules


def create_game():
    return SpillGame()
