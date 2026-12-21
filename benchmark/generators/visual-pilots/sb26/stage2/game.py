"""Immutable SB26 program-board semantics."""
from dataclasses import dataclass, replace
from functools import lru_cache
import json

from pipeline_new.game_base import (
    GameStatus, StateBase, TracedGameBase, TransitionOutcome, decode_click, encode_click,
)


RULES = ("select_card", "place_card", "swap_cards", "run_program", "match_pattern", "energy_limit", "undo_edit")


@dataclass(frozen=True)
class Board:
    slots: tuple
    reserves: tuple
    rows: tuple
    expected: tuple
    maximum: int

    @property
    def positions(self):
        return self.slots + self.reserves


@lru_cache(maxsize=32)
def read_board(encoded):
    data = json.loads(encoded)
    rows = tuple((entry["color"], tuple(entry["slots"])) for entry in data["programs"])
    return Board(tuple(tuple(point) for point in data["slots"]),
                 tuple(tuple(point) for point in data["reserves"]), rows,
                 tuple(data["expected"]), data["energy"])


@dataclass(frozen=True)
class State(StateBase):
    board: Board
    cards: tuple
    selected: int
    energy: int
    history: tuple = ()
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {
            "board": [[list(point) for point in self.board.slots], [list(point) for point in self.board.reserves],
                      [[color, list(indices)] for color, indices in self.board.rows],
                      list(self.board.expected), self.board.maximum],
            "cards": [list(card) if card else None for card in self.cards],
            "selected": self.selected, "energy": self.energy,
            "history": [[list(card) if card else None for card in entry] for entry in self.history],
            "status": self.status.value,
        }


def clicked_index(state, x, y):
    for index, (left, top) in enumerate(state.board.positions):
        if left <= x < left + 6 and top <= y < top + 6:
            return index
    return -1


def matches_program(state):
    rows = dict(state.board.rows[1:])
    result = []

    def evaluate(indices, active):
        for index in indices:
            card = state.cards[index]
            if not card:
                return False
            if card[0] == "call":
                color = card[1]
                if color in active or not evaluate(rows[color], active | {color}):
                    return False
            else:
                result.append(card[1])
                if len(result) > len(state.board.expected):
                    return False
        return True

    return evaluate(state.board.rows[0][1], set()) and tuple(result) == state.board.expected


class Game(TracedGameBase[State]):
    coordinate_clicks = True
    complete_finite_model = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        logical = {key: level[key] for key in ("slots", "reserves", "programs", "expected", "energy")}
        board = read_board(json.dumps(logical, sort_keys=True, separators=(",", ":")))
        cards = tuple(tuple(card) if card is not None else None for card in level["cards"])
        return State(board, cards, -1, board.maximum)

    def validate_level(self, level):
        state = self.initial_game(level, 0)
        points = state.board.positions
        if len(points) != len(state.cards) or any(x < 0 or x + 6 > 64 or y < 0 or y + 6 > 64 for x, y in points):
            return ["Each program and supply position needs one card value and six screen pixels."]
        if any(abs(x - xx) < 6 and abs(y - yy) < 6 for i, (x, y) in enumerate(points)
               for xx, yy in points[:i]):
            return ["Click targets must not overlap."]
        rows = state.board.rows
        if sorted(i for _, indices in rows for i in indices) != list(range(len(state.board.slots))):
            return ["Every slot must belong to exactly one routine."]
        if len({color for color, _ in rows}) != len(rows):
            return ["Routine colors must be distinct."]
        if any(card and card[0] == "call" and
               (index >= len(state.board.slots) or card[1] not in dict(rows[1:]))
               for index, card in enumerate(state.cards)):
            return ["Routine links stay fixed in program slots and point to a secondary routine."]
        return []

    def exposed_rules(self, level):
        return (*RULES, "call_routine") if len(level["programs"]) > 1 else RULES

    def get_actions(self, state):
        return (5, 6, 7) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        if state.status is not GameStatus.RUNNING:
            return ()
        return (5, 7, encode_click(0, 63),
                *(encode_click(x + 2, y + 2) for x, y in state.board.positions))

    def get_status(self, state):
        return state.status

    def resolve_transition(self, state, action):
        if action == 5:
            remaining = state.energy - 1
            won = matches_program(state)
            status = GameStatus.WON if won else GameStatus.LOST if remaining == 0 else GameStatus.RUNNING
            events = ["run_program", "energy_limit"]
            if won:
                events.append("match_pattern")
                if len(state.board.rows) > 1:
                    events.append("call_routine")
            return TransitionOutcome(replace(state, selected=-1, energy=remaining, status=status), tuple(events))
        if action == 7:
            if not state.history:
                return TransitionOutcome(state, ())
            return TransitionOutcome(replace(state, cards=state.history[-1], history=state.history[:-1],
                                             selected=-1), ("undo_edit",))
        index = clicked_index(state, *decode_click(action))
        if index == -1 or (state.cards[index] and state.cards[index][0] == "call"):
            return TransitionOutcome(state, ())
        old = state.selected
        if old == -1:
            if not state.cards[index]:
                return TransitionOutcome(state, ())
            return TransitionOutcome(replace(state, selected=index), ("select_card",))
        if old == index:
            return TransitionOutcome(replace(state, selected=-1), ("select_card",))
        supply = len(state.board.slots)
        if old >= supply and index >= supply and state.cards[index] is not None:
            return TransitionOutcome(replace(state, selected=index), ("select_card",))
        cards = list(state.cards)
        cards[index], cards[old] = cards[old], cards[index]
        remaining = state.energy - 1
        status = GameStatus.LOST if remaining == 0 else GameStatus.RUNNING
        event = "place_card" if state.cards[index] is None else "swap_cards"
        return TransitionOutcome(replace(state, cards=tuple(cards), selected=-1, energy=remaining,
                                         history=(*state.history, state.cards), status=status),
                                 (event, "energy_limit"))


def create_game():
    return Game()
