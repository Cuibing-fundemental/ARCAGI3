"""Pure state and search actions for the authored socket-fitting maps."""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


PORTS = (8, 13)
ARROWS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
RULES = ("selection", "translation", "rotation", "pairing", "step_budget")


@lru_cache(maxsize=2048)
def rotate_pixels(pixels, turns):
    """ARC uses clockwise quarter-turns about the sprite bounds."""
    result = pixels
    for _ in range(turns):
        result = tuple(zip(*result[::-1]))
    return result


@lru_cache(maxsize=2048)
def geometry(pixels, turns):
    rows = rotate_pixels(pixels, turns)
    solid = tuple((x, y) for y, row in enumerate(rows) for x, color in enumerate(row) if color >= 0)
    ports = tuple((x, y, color) for y, row in enumerate(rows) for x, color in enumerate(row) if color in PORTS)
    return len(rows[0]), len(rows), solid, ports


@dataclass(frozen=True)
class Piece:
    pixels: tuple
    x: int
    y: int
    turns: int

    def geometry(self):
        return geometry(self.pixels, self.turns)


@dataclass(frozen=True)
class State(StateBase):
    map_id: str
    width: int
    height: int
    background: int
    masked: bool
    budget: int
    pieces: tuple
    selected: int | None
    spent: int = 0
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {
            "map_id": self.map_id,
            "pieces": [[piece.x, piece.y, piece.turns] for piece in self.pieces],
            "selected": self.selected,
            "spent": self.spent,
            "status": self.status.value,
        }

    def screen_geometry(self):
        scale = min(64 // self.width, 64 // self.height)
        return scale, (64 - self.width * scale) // 2, (64 - self.height * scale) // 2

    def hit(self, x, y):
        for index, piece in enumerate(self.pieces):
            width, height, _, _ = piece.geometry()
            local_x, local_y = x - piece.x, y - piece.y
            if 0 <= local_x < width and 0 <= local_y < height:
                if rotate_pixels(piece.pixels, piece.turns)[local_y][local_x] >= 0:
                    return index
        return None

    def port_counts(self):
        return Counter((piece.x + x, piece.y + y, color)
                       for piece in self.pieces for x, y, color in piece.geometry()[3])


def create_game():
    return SocketGame()


class SocketGame(TracedGameBase):
    complete_finite_model = True
    coordinate_clicks = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        pieces = tuple(Piece(tuple(tuple(row) for row in piece["pixels"]),
                             piece["position"][0], piece["position"][1], piece["turns"])
                       for piece in level["pieces"])
        return State(level["id"], level["width"], level["height"], level["background"],
                     level["masked"], level["budget"], pieces, level["selected"])

    def validate_level(self, level):
        state = self.initial_game(level, 0)
        for piece in state.pieces:
            if any(len(row) != len(piece.pixels[0]) for row in piece.pixels):
                return ["Piece pixels must form a rectangular matrix."]
            width, height, solid, ports = piece.geometry()
            if not solid or not ports or piece.x + width > state.width or piece.y + height > state.height:
                return ["Each piece needs visible matching ports and must fit inside the board."]
            if any(len(piece.pixels) > size or len(piece.pixels[0]) > size for size in (state.width, state.height)):
                return ["Each piece must fit in every orientation."]
        if state.selected is not None and not 0 <= state.selected < len(state.pieces):
            return ["Initial selection is outside the piece list."]
        if any(count % 2 for count in Counter(color for _, _, color in state.port_counts().elements()).values()):
            return ["Every port color must occur an even number of times."]
        return []

    def get_actions(self, state):
        return (1, 2, 3, 4, 5, 6) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.status is not GameStatus.RUNNING:
            return ()
        if state.spent + 1 >= state.budget:
            return (1,)
        scale, left, top = state.screen_geometry()
        # Input effects depend only on the first opaque piece, or a miss. Use
        # a representative for every visible hit class and for the letterbox.
        occupied = set()
        clicks = []
        for piece in state.pieces:
            solids = {(piece.x + x, piece.y + y) for x, y in piece.geometry()[2]}
            available = solids - occupied
            if available:
                x, y = min(available, key=lambda point: (point[1], point[0]))
                clicks.append(encode_click(left + scale * x, top + scale * y))
            occupied.update(solids)
        if left or top:
            clicks.append(encode_click(0, 0))
        elif len(occupied) < state.width * state.height:
            x, y = next((x, y) for y in range(state.height) for x in range(state.width)
                        if (x, y) not in occupied)
            clicks.append(encode_click(scale * x, scale * y))
        return (1, 2, 3, 4, 5, *clicks)

    def get_status(self, state):
        return state.status

    def exposed_rules(self, level):
        return RULES

    def resolve_transition(self, state, action):
        spent = state.spent + 1
        if spent >= state.budget:
            return TransitionOutcome(replace(state, spent=spent, status=GameStatus.LOST), ("step_budget",))
        if action >= 6:
            x, y = decode_click(action)
            scale, left, top = state.screen_geometry()
            grid_x, grid_y = (x - left) // scale, (y - top) // scale
            clicked = state.hit(grid_x, grid_y) if 0 <= grid_x < state.width and 0 <= grid_y < state.height else None
            if clicked is None:
                return TransitionOutcome(replace(state, spent=spent), ())
            selection = None if clicked == state.selected else clicked
            return TransitionOutcome(replace(state, selected=selection, spent=spent), ("selection",))
        if state.selected is None:
            return TransitionOutcome(replace(state, spent=spent), ())
        current = state.pieces[state.selected]
        if action == 5:
            turns = (current.turns + 1) % 4
            width, height, _, _ = geometry(current.pixels, turns)
            piece = replace(current, turns=turns, x=min(current.x, state.width - width),
                            y=min(current.y, state.height - height))
            events = ("rotation",)
        else:
            dx, dy = ARROWS[action]
            x, y = current.x + dx, current.y + dy
            width, height, _, _ = current.geometry()
            valid = 0 <= x <= state.width - width and 0 <= y <= state.height - height
            piece = replace(current, x=x, y=y) if valid else current
            events = ("translation",) if valid else ()
        pieces = state.pieces[:state.selected] + (piece,) + state.pieces[state.selected + 1:]
        moved = replace(state, pieces=pieces, spent=spent)
        if all(count == 2 for count in moved.port_counts().values()):
            return TransitionOutcome(replace(moved, status=GameStatus.WON), (*events, "pairing"))
        return TransitionOutcome(moved, events)
