"""Game scaffold only; implement coherent semantics from stage1 rules and maps."""
from dataclasses import dataclass
from pipeline_new.game_base import Action, TracedGameBase, TransitionOutcome, GameStatus, JSONValue, LevelSpec, StateBase


@dataclass(frozen=True)
class State(StateBase):
    # Add every causal state field, using immutable values where possible.
    def to_json(self) -> JSONValue:
        raise NotImplementedError("Implement complete game state serialization")


class Game(TracedGameBase[State]):
    complete_finite_model = False
    coordinate_clicks = False
    search_actions_complete = False

    # For a coordinate game, set coordinate_clicks = True and implement
    # search_actions(self, state). Import encode_click, decode_click, and
    # action_kind from pipeline_new.game_base for actual screen clicks.
    # Only claim complete search when the representatives cover every click effect.

    def initial_game(self, level: LevelSpec, seed: int) -> State:
        raise NotImplementedError("Implement initial state construction")

    def get_actions(self, state: State) -> tuple[Action, ...]:
        raise NotImplementedError("Implement available ARC action kinds 1 through 7")

    def search_actions(self, state: State) -> tuple[Action, ...]:
        raise NotImplementedError("Return concrete representative inputs for this state in stable order")

    def resolve_transition(self, state: State, action: Action) -> TransitionOutcome[State]:
        raise NotImplementedError("Return state and events emitted by executed mechanic branches")

    def get_status(self, state: State) -> GameStatus:
        raise NotImplementedError("Implement running, won, and lost conditions")

    def validate_level(self, level: LevelSpec) -> list[str]:
        raise NotImplementedError("Implement map legality checks")

    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        raise NotImplementedError("Inspect physical map objects and trigger conditions")


def create_game() -> Game:
    return Game()
