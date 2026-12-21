"""Fixed ARC lifecycle with generated rendering and action conversion hooks."""
from __future__ import annotations

from abc import ABC, abstractmethod
import copy
import inspect
from typing import Generic, TypeAlias, final

import numpy as np
from . import common  # Register the pinned local ARC engine before importing it.
from arcengine import ARCBaseGame, ActionInput, Camera, GameAction, Level, Sprite
from .game_base import (Action, GameBase, JSONValue, LevelSpec, StateT, _check_method, action_available,
                        action_kind, checked_actions, decode_click, encode_click, validate_game)

Frame: TypeAlias = list[list[int]] | np.ndarray
_ADAPTER_METHODS = {"render_state": ("state", "level"), "to_arc_action": ("action",),
                    "from_arc_action": ("arc_action",)}
_ADAPTER_FIXED = ("__init__", "get_state", "snapshot", "get_actions", "set_level_input_limits", "_out_of_inputs", "on_set_level", "step", "handle_reset",
                  "_input_state", "_paint", "_sync_status", "_restore_status", "perform_action", "complete_action", "set_level", "full_reset",
                  "_set_action", "is_action_complete", "is_last_level", "current_level", "camera", "level_index",
                  "win", "lose")


class AdapterBase(ARCBaseGame, ABC, Generic[StateT]):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_adapter_class(cls)

    @final
    def __init__(self, game: GameBase[StateT], levels: list[LevelSpec], seed: int = 0):
        validate_game(game)
        _check_action_conversion(type(self), game)
        if not levels:
            raise ValueError("Adapter requires at least one level")
        # Each engine session owns a separate current game state.
        self.game_model = copy.deepcopy(game)
        self.level_specs = copy.deepcopy(levels)
        self.game_seed = seed
        self.pending_advance = False
        self._level_input_limits: tuple[int, ...] = ()
        native = [Level([Sprite([[5] * 64 for _ in range(64)], name="game-frame", collidable=False)],
                        grid_size=(64, 64), name=level["id"]) for level in self.level_specs]
        super().__init__("pipeline-new", native, Camera(0, 0, 64, 64, interfaces=[]),
                         available_actions=list(range(1, 8)), seed=seed)
        self._available_actions = list(self.get_actions())

    @abstractmethod
    def render_state(self, state: StateT, level: LevelSpec) -> Frame:
        raise NotImplementedError

    def to_arc_action(self, action: Action) -> ActionInput:
        kind = action_kind(action)
        if kind == 6 and self.game_model.coordinate_clicks:
            x, y = decode_click(action)
            return ActionInput(id=GameAction.ACTION6, data={"x": x, "y": y})
        if action != kind:
            raise ValueError("An encoded click requires a coordinate game")
        return ActionInput(id=GameAction.from_id(kind))

    def from_arc_action(self, arc_action: ActionInput) -> Action:
        if arc_action.id == GameAction.ACTION6 and self.game_model.coordinate_clicks:
            if "x" not in arc_action.data or "y" not in arc_action.data:
                raise ValueError("ACTION6 requires x and y coordinates")
            return encode_click(arc_action.data["x"], arc_action.data["y"])
        return arc_action.id.value

    @final
    def get_state(self) -> StateT:
        return self.game_model.get_state()

    @final
    def snapshot(self) -> JSONValue:
        return self.game_model.serialize_state(self.get_state())

    @final
    def set_level_input_limits(self, limits):
        limits = tuple(limits)
        if len(limits) != len(self.level_specs) or any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("Expected a positive input limit for each level")
        self._level_input_limits = limits

    @final
    def _out_of_inputs(self):
        return bool(self._level_input_limits) and self._level_inputs_used >= self._level_input_limits[self.level_index]

    @final
    def get_actions(self) -> tuple[Action, ...]:
        if self._out_of_inputs() and not self.pending_advance:
            return ()
        return checked_actions(self.game_model, self._input_state())

    @final
    def _input_state(self) -> StateT:
        if self.pending_advance:
            next_level = copy.deepcopy(self.level_specs[self.level_index + 1])
            return self.game_model.initial_game(next_level, self.game_seed)
        return self.get_state()

    @final
    def on_set_level(self, level):
        self.pending_advance = False
        self._level_inputs_used = 0
        self.game_model.reset(self.level_specs[self.level_index], self.game_seed)
        self._paint()
        self._sync_status()

    @final
    def _paint(self):
        pixels = np.asarray(self.render_state(self.get_state(), copy.deepcopy(self.level_specs[self.level_index])))
        if pixels.shape != (64, 64) or not np.issubdtype(pixels.dtype, np.integer) or np.any(pixels < 0) or np.any(pixels > 15):
            raise ValueError("render_state must return a 64x64 integer palette frame (0..15)")
        self.current_level.get_sprites()[0].pixels = pixels.astype(np.int8)

    @final
    def _sync_status(self):
        state = self.get_state()
        if self.game_model.is_goal(state):
            self._score += 1
            if self.is_last_level():
                self.win()
            else:
                self.pending_advance = True
        elif self.game_model.is_terminal(state) or self._out_of_inputs():
            self.lose()
        self._available_actions = list(self.get_actions())

    @final
    def handle_reset(self):
        self.full_reset()

    @final
    def _restore_status(self):
        # ARC resets engine status after initialization hooks, including on RESET.
        # Restore terminal flags without awarding the completed level twice.
        state = self.get_state()
        if self.game_model.is_goal(state) and self.is_last_level():
            self.win()
        elif self.game_model.is_terminal(state) and not self.game_model.is_goal(state):
            self.lose()

    @final
    def step(self):
        if self.action.id != GameAction.RESET:
            action = self.from_arc_action(self.action)
            if not action_available(self.game_model, self._input_state(), action):
                raise ValueError("ARC input must decode to an available game action")
            if self.pending_advance:
                self.set_level(self.level_index + 1)
            self.game_model.step(action)
            self._level_inputs_used += 1
            self._paint()
            self._sync_status()
        else:
            self._restore_status()
        self.complete_action()


def _check_adapter_class(cls: type) -> None:
    for name, parameters in _ADAPTER_METHODS.items():
        _check_method(cls, name, parameters)
    for name in _ADAPTER_FIXED:
        if inspect.getattr_static(cls, name) is not inspect.getattr_static(AdapterBase, name):
            raise TypeError(f"Do not override AdapterBase.{name}; implement rendering and action mapping only")


def _check_action_conversion(cls, game):
    if game.coordinate_clicks:
        for name in ("to_arc_action", "from_arc_action"):
            if inspect.getattr_static(cls, name) is not inspect.getattr_static(AdapterBase, name):
                raise TypeError(f"Coordinate games must inherit AdapterBase.{name}")


def validate_adapter(adapter: object) -> AdapterBase:
    if not isinstance(adapter, AdapterBase):
        raise TypeError("create_adapter() must return an instance of pipeline_new.adapter_base.AdapterBase")
    _check_adapter_class(type(adapter))
    if any(name in vars(adapter) for name in (*_ADAPTER_FIXED, *_ADAPTER_METHODS)):
        raise TypeError("Adapter contract methods must not be replaced on an instance")
    validate_game(adapter.game_model)
    _check_action_conversion(type(adapter), adapter.game_model)
    return adapter
