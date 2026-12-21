"""Pure tile, portal, and resource rules for the LS20 course."""
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json

from pipeline_new.game_base import GameStatus, StateBase, TracedGameBase, TransitionOutcome


DIRECTIONS = {1: (0, -5), 2: (0, 5), 3: (-5, 0), 4: (5, 0)}
ATTRIBUTES = {"shape": (0, 6), "color": (1, 4), "rotation": (2, 4)}
CORE_RULES = ("move_player", "block_step", "spend_step", "lose_life", "claim_goal")


@dataclass(frozen=True)
class Board:
    key: str
    start: tuple
    start_attrs: tuple
    walls: frozenset
    goals: tuple
    triggers: tuple
    refills: tuple
    budget: int
    decrement: int
    hint_skip: bool


@lru_cache(maxsize=32)
def board_from_json(raw):
    level = json.loads(raw)
    return Board(
        sha256(raw.encode()).hexdigest(),
        tuple(level["start"]), tuple(level["start_attrs"]), frozenset(map(tuple, level["walls"])),
        tuple((tuple(row["at"]), tuple(row["attrs"])) for row in level["goals"]),
        tuple((tuple(row["at"]), row["kind"]) for row in level["triggers"]),
        tuple(map(tuple, level["refills"])), level["step_budget"], level["decrement"], level["hint_skip"],
    )


@dataclass(frozen=True)
class State(StateBase):
    board: Board
    position: tuple
    attrs: tuple
    remaining: int
    lives: int
    claimed: int = 0
    spent_refills: int = 0
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {"board": self.board.key, "position": list(self.position), "attrs": list(self.attrs),
                "remaining": self.remaining, "lives": self.lives, "claimed": self.claimed,
                "spent_refills": self.spent_refills, "status": self.status.value}


def occupied(cell, destination):
    x, y = destination
    return x <= cell[0] < x + 5 and y <= cell[1] < y + 5


class Game(TracedGameBase):
    complete_finite_model = True
    search_actions_complete = True

    def initial_game(self, level, seed):
        physical = {key: level[key] for key in ("start", "start_attrs", "walls", "goals", "triggers",
                                                "refills", "step_budget", "decrement", "hint_skip")}
        board = board_from_json(json.dumps(physical, sort_keys=True, separators=(",", ":")))
        return State(board, board.start, board.start_attrs, board.budget, level["life_budget"])

    def get_actions(self, state):
        return tuple(DIRECTIONS) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        return self.get_actions(state)

    def get_status(self, state):
        return state.status

    def exposed_rules(self, level):
        rules = list(CORE_RULES)
        if level["triggers"]:
            rules.append("change_attributes")
        if level["refills"]:
            rules.append("refill_steps")
        return tuple(rules)

    def resolve_transition(self, state, action):
        board = state.board
        dx, dy = DIRECTIONS[action]
        x, y = state.position
        target = x + dx, y + dy
        on_board = 0 <= target[0] <= 59 and 0 <= target[1] <= 59
        blocked = not on_board or any(occupied(point, target) for point in board.walls)
        blocked = blocked or any(
            not state.claimed & (1 << index) and occupied(point, target) and attrs != state.attrs
            for index, (point, attrs) in enumerate(board.goals)
        )
        attrs = list(state.attrs)
        spent_refills = state.spent_refills
        events = ["block_step" if blocked else "move_player"]
        hint_pause = False
        claimed = state.claimed
        if not blocked:
            for point, trigger in board.triggers:
                if occupied(point, target):
                    field, count = ATTRIBUTES[trigger]
                    attrs[field] = (attrs[field] + 1) % count
                    events.append("change_attributes")
                    hint_pause |= board.hint_skip and any(
                        not claimed & (1 << index) and tuple(attrs) == required
                        for index, (_, required) in enumerate(board.goals)
                    )
            for index, point in enumerate(board.refills):
                if occupied(point, target) and not spent_refills & (1 << index):
                    spent_refills |= 1 << index
                    events.append("refill_steps")
            if not hint_pause:
                for index, (goal, required) in enumerate(board.goals):
                    if target == goal and tuple(attrs) == required and not claimed & (1 << index):
                        claimed |= 1 << index
                        events.append("claim_goal")
        if hint_pause:
            steps = board.budget if spent_refills != state.spent_refills else state.remaining
        elif spent_refills != state.spent_refills:
            steps = board.budget
        else:
            steps = state.remaining - board.decrement
            events.append("spend_step")
        branch = replace(state, position=state.position if blocked else target, attrs=tuple(attrs),
                         remaining=steps, claimed=claimed, spent_refills=spent_refills)
        if claimed == (1 << len(board.goals)) - 1:
            branch = replace(branch, status=GameStatus.WON)
        elif steps < 0:
            lives = state.lives - 1
            events.append("lose_life")
            if not lives:
                branch = replace(branch, lives=0, status=GameStatus.LOST)
            else:
                branch = State(board, board.start, board.start_attrs, board.budget, lives)
        return TransitionOutcome(branch, tuple(dict.fromkeys(events)))

    def validate_level(self, level):
        start = tuple(level["start"])
        walls = set(map(tuple, level["walls"]))
        subject_cells = [start, *(tuple(row["at"]) for row in level["triggers"]),
                         *(tuple(row["at"]) for row in level["goals"]), *map(tuple, level["refills"])]
        if len(subject_cells) != len(set(subject_cells)) or walls & set(subject_cells):
            return ["The start, modifiers, refills, portals, and walls must occupy separate tiles."]
        return []


def create_game():
    return Game()
