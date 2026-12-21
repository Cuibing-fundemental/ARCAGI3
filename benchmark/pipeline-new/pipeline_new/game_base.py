"""Engine-independent contracts for generated games and complete causal states."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import copy
from enum import Enum
import hashlib
import inspect
import json
from typing import Any, ClassVar, Generic, TypeAlias, TypeVar, final

from .actions import action_kind, decode_click, encode_click

Action: TypeAlias = int
LevelSpec: TypeAlias = dict[str, Any]
JSONValue: TypeAlias = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


def _check_method(cls: type, name: str, parameters: tuple[str, ...]) -> None:
    method = inspect.getattr_static(cls, name, None)
    if getattr(method, "__isabstractmethod__", False):
        return
    expected = "(" + ", ".join(("self", *parameters)) + ")"
    if not inspect.isfunction(method):
        raise TypeError(f"{cls.__name__}.{name} must be an instance method {expected}; "
                        "do not use @property, @staticmethod, or @classmethod")
    signature = inspect.signature(method)
    actual = tuple(signature.parameters.values())
    if (tuple(item.name for item in actual) != ("self", *parameters)
            or any(item.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD or item.default is not inspect.Parameter.empty
                   for item in actual)):
        raise TypeError(f"{cls.__name__}.{name} must have signature {expected}; received {signature}")
    if inspect.iscoroutinefunction(method) or inspect.isgeneratorfunction(method) or inspect.isasyncgenfunction(method):
        raise TypeError(f"{cls.__name__}.{name} must return a value synchronously")


def _json_text(value: JSONValue) -> str:
    def check(item):
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise TypeError("State JSON keys must be strings")
            for child in item.values():
                check(child)
        elif type(item) is list:
            for child in item:
                check(child)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise TypeError("State must contain only JSON-compatible values")
    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


class GameStatus(Enum):
    RUNNING = "running"
    WON = "won"
    LOST = "lost"


class StateBase(ABC):
    __slots__ = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_method(cls, "to_json", ())

    @abstractmethod
    def to_json(self) -> JSONValue:
        """Return all causal state, including random generator state when used."""
        raise NotImplementedError


StateT = TypeVar("StateT", bound=StateBase)
_GAME_METHODS = {"initial_game": ("level", "seed"), "get_actions": ("state",),
                 "search_actions": ("state",), "transition": ("state", "action"), "get_status": ("state",),
                 "validate_level": ("level",), "exposed_rules": ("level",),
                 "triggered_rules": ("state", "action", "next_state")}
_GAME_FIXED = ("__init__", "reset", "get_state", "step", "serialize_state", "is_terminal", "is_goal", "fingerprint")


class GameBase(ABC, Generic[StateT]):
    """Pure game semantics plus a fixed, isolated interactive session facade."""
    deterministic: ClassVar[bool] = True
    complete_finite_model: ClassVar[bool] = False
    coordinate_clicks: ClassVar[bool] = False
    search_actions_complete: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_game_class(cls)

    @final
    def __init__(self):
        self._current_state: StateT | None = None

    @abstractmethod
    def initial_game(self, level: LevelSpec, seed: int) -> StateT:
        """Build a fresh initial state without changing the current session."""
        raise NotImplementedError

    @abstractmethod
    def get_actions(self, state: StateT) -> tuple[Action, ...]:
        """Return available native action kinds 1..7. Terminal states return ()."""
        raise NotImplementedError

    def search_actions(self, state: StateT) -> tuple[Action, ...]:
        """Return stable concrete search actions, including encoded click representatives."""
        return self.get_actions(state)

    @abstractmethod
    def transition(self, state: StateT, action: Action) -> StateT:
        """Return a new state without modifying the input or current session."""
        raise NotImplementedError

    @abstractmethod
    def get_status(self, state: StateT) -> GameStatus:
        raise NotImplementedError

    @abstractmethod
    def validate_level(self, level: LevelSpec) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def exposed_rules(self, level: LevelSpec) -> tuple[str, ...]:
        """Inspect physical map contents independently of declared rule labels."""
        raise NotImplementedError

    @abstractmethod
    def triggered_rules(self, state: StateT, action: Action, next_state: StateT) -> tuple[str, ...]:
        raise NotImplementedError

    @final
    def reset(self, level: LevelSpec, seed: int = 0) -> StateT:
        errors = self.validate_level(copy.deepcopy(level))
        if not isinstance(errors, list) or any(not isinstance(error, str) for error in errors):
            raise TypeError("validate_level must return a list of error strings")
        if errors:
            raise ValueError(f"Invalid level: {errors}")
        state = self.initial_game(copy.deepcopy(level), seed)
        self.serialize_state(state)
        self.is_terminal(state)
        self._current_state = copy.deepcopy(state)
        return self.get_state()

    @final
    def get_state(self) -> StateT:
        if self._current_state is None:
            raise RuntimeError("Game is not initialized; call reset(level, seed) first")
        return copy.deepcopy(self._current_state)

    @final
    def step(self, action: Action) -> StateT:
        state = self.get_state()
        if self.is_terminal(state):
            raise ValueError("Cannot step a terminal game")
        if not action_available(self, state, action):
            raise ValueError("Action must be available in the current state")
        before = self.fingerprint(state)
        session_before = self.fingerprint(self._current_state)
        next_state = self.transition(state, action)
        if self.fingerprint(state) != before or self.fingerprint(self._current_state) != session_before:
            raise ValueError("transition must not mutate its input or current session")
        self.serialize_state(next_state)
        self.is_terminal(next_state)
        self._current_state = copy.deepcopy(next_state)
        return self.get_state()

    @final
    def serialize_state(self, state: StateT) -> JSONValue:
        if not isinstance(state, StateBase):
            raise TypeError("Game states must inherit StateBase and implement to_json()")
        value = state.to_json()
        _json_text(value)
        return copy.deepcopy(value)

    @final
    def is_terminal(self, state: StateT) -> bool:
        status = self.get_status(state)
        if not isinstance(status, GameStatus):
            raise TypeError("get_status must return GameStatus")
        return status is not GameStatus.RUNNING

    @final
    def is_goal(self, state: StateT) -> bool:
        status = self.get_status(state)
        if not isinstance(status, GameStatus):
            raise TypeError("get_status must return GameStatus")
        return status is GameStatus.WON

    @final
    def fingerprint(self, state: StateT) -> str:
        return hashlib.sha256(_json_text(self.serialize_state(state)).encode("utf-8")).hexdigest()


def _check_game_class(cls: type) -> None:
    for name, parameters in _GAME_METHODS.items():
        _check_method(cls, name, parameters)
    for name in _GAME_FIXED:
        if inspect.getattr_static(cls, name) is not inspect.getattr_static(GameBase, name):
            raise TypeError(f"Do not override GameBase.{name}; implement the abstract game hooks")
    for name in ("deterministic", "complete_finite_model", "coordinate_clicks", "search_actions_complete"):
        if type(inspect.getattr_static(cls, name)) is not bool:
            raise TypeError(f"{name} must be a boolean class attribute, not a method or property")
    if cls.coordinate_clicks and inspect.getattr_static(cls, "search_actions") is GameBase.search_actions:
        raise TypeError("A coordinate game must implement search_actions")


def validate_game(model: object) -> GameBase:
    if not isinstance(model, GameBase):
        raise TypeError("create_game() must return an instance of pipeline_new.game_base.GameBase")
    _check_game_class(type(model))
    if isinstance(model, TracedGameBase):
        _check_method(type(model), "resolve_transition", ("state", "action"))
        if "resolve_transition" in vars(model):
            raise TypeError("resolve_transition must not be replaced on an instance")
        for name in ("transition", "triggered_rules"):
            if inspect.getattr_static(type(model), name) is not inspect.getattr_static(TracedGameBase, name):
                raise TypeError(f"Do not override TracedGameBase.{name}")
    if any(name in vars(model) for name in (*_GAME_FIXED, *_GAME_METHODS,
                                           "coordinate_clicks", "search_actions_complete")):
        raise TypeError("Game contract methods and click metadata must not be replaced on an instance")
    if model.deterministic is not True or type(model.complete_finite_model) is not bool:
        raise TypeError("GameBase requires deterministic = True and boolean complete_finite_model")
    return model


def checked_actions(model: GameBase, state: StateBase) -> tuple[Action, ...]:
    actions = model.get_actions(state)
    if not isinstance(actions, tuple) or any(type(action) is not int or not 1 <= action <= 7 for action in actions):
        raise TypeError("get_actions must return a tuple of integer action IDs 1 through 7")
    if len(set(actions)) != len(actions):
        raise ValueError("get_actions must not return duplicate actions")
    if model.is_terminal(state) and actions:
        raise ValueError("Terminal states must have no available actions")
    return actions


def _action_is_available(model, available, action):
    try:
        kind = action_kind(action)
    except ValueError:
        return False
    if kind not in available:
        return False
    if kind == 6:
        return (action != 6) if getattr(model, "coordinate_clicks", False) else action == 6
    return True


def action_available(model: GameBase, state: StateBase, action: Action) -> bool:
    """Check a concrete action against native availability, independently of search representatives."""
    return _action_is_available(model, checked_actions(model, state), action)


def checked_search_actions(model: GameBase, state: StateBase) -> tuple[Action, ...]:
    available = checked_actions(model, state)
    search_actions = getattr(model, "search_actions", None)
    if search_actions is None:
        if getattr(model, "coordinate_clicks", False):
            raise TypeError("A coordinate game must implement search_actions")
        return available
    if isinstance(model, GameBase) and type(model).search_actions is GameBase.search_actions:
        return available
    fingerprint = model.fingerprint(state) if isinstance(model, GameBase) else None
    actions = search_actions(state)
    if type(actions) is not tuple or any(type(action) is not int for action in actions):
        raise TypeError("search_actions must return a tuple of integer actions")
    if len(set(actions)) != len(actions):
        raise ValueError("search_actions must not return duplicate actions")
    if available == () and model.is_terminal(state) and actions:
        raise ValueError("Terminal states must have no search actions")
    if any(not _action_is_available(model, available, action) for action in actions):
        raise ValueError("search_actions must return concrete available actions")
    repeated = search_actions(state)
    if (type(repeated) is not tuple or any(type(action) is not int for action in repeated)
            or repeated != actions):
        raise ValueError("search_actions must return a stable ordered tuple")
    if fingerprint is not None and model.fingerprint(state) != fingerprint:
        raise ValueError("search_actions must not mutate its input state")
    return actions


@dataclass(frozen=True)
class TransitionOutcome(Generic[StateT]):
    state: StateT
    events: tuple[str, ...]


class TracedGameBase(GameBase[StateT]):
    """New games compute state and causal events in one pure execution."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_method(cls, "resolve_transition", ("state", "action"))
        for name in ("transition", "triggered_rules"):
            if inspect.getattr_static(cls, name) is not inspect.getattr_static(TracedGameBase, name):
                raise TypeError(f"Do not override TracedGameBase.{name}; implement resolve_transition")

    @abstractmethod
    def resolve_transition(self, state: StateT, action: Action) -> TransitionOutcome[StateT]:
        """Emit events inside the branches that actually execute each mechanism."""
        raise NotImplementedError

    @final
    def transition(self, state: StateT, action: Action) -> StateT:
        return transition_outcome(self, state, action).state

    @final
    def triggered_rules(self, state: StateT, action: Action, next_state: StateT) -> tuple[str, ...]:
        """Compatibility query; validators consume the original outcome directly."""
        outcome = transition_outcome(self, state, action)
        if self.fingerprint(outcome.state) != self.fingerprint(next_state):
            raise ValueError("Event query next_state does not match the transition")
        return outcome.events


def transition_outcome(model: GameBase, state: StateT, action: Action) -> TransitionOutcome[StateT]:
    if isinstance(model, TracedGameBase):
        result = model.resolve_transition(state, action)
    else:
        # Keep previously published games playable without weakening new generation.
        next_state = model.transition(state, action)
        result = TransitionOutcome(next_state, model.triggered_rules(state, action, next_state))
    if not isinstance(result, TransitionOutcome) or not isinstance(result.state, StateBase):
        raise TypeError("resolve_transition must return TransitionOutcome(state, events)")
    if (type(result.events) is not tuple or any(type(item) is not str for item in result.events)
            or len(result.events) != len(set(result.events))):
        raise TypeError("Transition events must be a tuple of unique rule ID strings")
    return result
