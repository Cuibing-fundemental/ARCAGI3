"""Engine-independent symbol rewriting and editing."""
from dataclasses import dataclass, replace
from functools import lru_cache
import json

from pipeline_new.game_base import GameStatus, StateBase, TracedGameBase, TransitionOutcome


@dataclass(frozen=True)
class Puzzle:
    rules: tuple
    source: tuple
    target: tuple
    mode: str
    split: int
    budget: int


@lru_cache(maxsize=32)
def parse(raw):
    data = json.loads(raw)
    return Puzzle(tuple((tuple(left), tuple(right)) for left, right in data["rules"]),
                  tuple(data["source"]), tuple(data["target"]), data["mode"],
                  data["split"], data["budget"])


@dataclass(frozen=True)
class State(StateBase):
    puzzle: Puzzle
    selected: int
    values: tuple
    remaining: int
    status: GameStatus = GameStatus.RUNNING

    def to_json(self):
        return {"selected": self.selected, "values": list(self.values),
                "remaining": self.remaining, "status": self.status.value}

    def effective_rules(self):
        if self.puzzle.mode == "target":
            return self.puzzle.rules
        return tuple((tuple((v + self.values[i * 2]) % 7 for v in left),
                      tuple((v + self.values[i * 2 + 1]) % 7 for v in right))
                     for i, (left, right) in enumerate(self.puzzle.rules))

    def target(self):
        return self.values if self.puzzle.mode == "target" else self.puzzle.target


def matches(state):
    """Check ordered token matching and an optional intermediate alphabet."""
    source, target = state.puzzle.source, state.target()
    rules = state.effective_rules()
    split = state.puzzle.split
    source_index = target_index = 0
    while source_index < len(source):
        for left, right in rules[:split or len(rules)]:
            if source[source_index:source_index + len(left)] != left:
                continue
            if split:
                chunks = [next((side_out for side_in, side_out in rules[split:]
                                if side_in[0] == symbol), None) for symbol in right]
                if None in chunks:
                    continue
                right = tuple(symbol for chunk in chunks for symbol in chunk)
            if target[target_index:target_index + len(right)] != right:
                return False
            source_index += len(left)
            target_index += len(right)
            break
        else:
            return False
    return True


class RewriteGame(TracedGameBase[State]):
    search_actions_complete = True
    complete_finite_model = True

    def initial_game(self, level, seed):
        puzzle = parse(json.dumps(level["puzzle"], sort_keys=True, separators=(",", ":")))
        values = puzzle.target if puzzle.mode == "target" else (0,) * (len(puzzle.rules) * 2)
        return State(puzzle, 0, values, puzzle.budget)

    def get_actions(self, state):
        return (1, 2, 3, 4) if state.status is GameStatus.RUNNING else ()

    def search_actions(self, state):
        return self.get_actions(state)

    def resolve_transition(self, state, action):
        remaining = state.remaining - 1
        status = GameStatus.LOST if remaining == 0 else GameStatus.RUNNING
        if action in (3, 4):
            cursor = (state.selected + (-1 if action == 3 else 1)) % len(state.values)
            return TransitionOutcome(replace(state, selected=cursor, remaining=remaining, status=status),
                                     ("budget", "choose_edit"))
        index = state.selected
        value = (state.values[index] + (-1 if action == 1 else 1)) % 7
        updated = state.values[:index] + (value,) + state.values[index + 1:]
        edited = replace(state, values=updated, remaining=remaining, status=status)
        events = ("budget", "cycle_symbol")
        if state.puzzle.split:
            events += ("chain_alphabets",)
        if matches(edited):
            edited = replace(edited, status=GameStatus.WON)
            events += ("complete_translation",)
        return TransitionOutcome(edited, events)

    def get_status(self, state):
        return state.status

    def validate_level(self, level):
        state = self.initial_game(level, 0)
        puzzle, layout = state.puzzle, level["layout"]
        if puzzle.split and not 0 < puzzle.split < len(puzzle.rules):
            return ["A chain needs a rule in each of its two alphabets"]
        if len(layout["rules"]) != len(puzzle.rules):
            return ["Rule and rule-layout counts must agree"]
        for (left, right), (draw_left, draw_right) in zip(puzzle.rules, layout["rules"], strict=True):
            if (len(left), len(right)) != (len(draw_left), len(draw_right)):
                return ["Every rule symbol needs one position"]
        if (len(puzzle.source), len(puzzle.target)) != (len(layout["source"]), len(layout["target"])):
            return ["Message rows and layout counts must agree"]
        if not state.values or matches(state):
            return ["A lesson needs nonempty edits and an unsolved board"]
        return []

    def exposed_rules(self, level):
        core = ("budget", "choose_edit", "cycle_symbol", "complete_translation")
        return (*core, "chain_alphabets") if level["puzzle"]["split"] else core


def create_game():
    return RewriteGame()
