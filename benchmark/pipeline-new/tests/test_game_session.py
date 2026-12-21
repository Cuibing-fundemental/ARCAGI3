"""Game session isolation, pure branching, and complete state contracts."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline_new.game_base import GameBase, GameStatus, StateBase, checked_actions, validate_game
from pipeline_new.runtime import load_game, validate
from .fixtures import level, prepare


class GameSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ctx = prepare(Path(self.temp.name))
        self.game = load_game(self.ctx)

    def tearDown(self):
        self.temp.cleanup()

    def test_initialization_and_pure_branching_do_not_commit_state(self):
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            self.game.get_state()
        self.game.reset(level(), 0)
        initial = self.game.get_state()
        root = self.game.initial_game(level(width=4), 0)
        child = self.game.transition(root, 4)
        self.assertEqual(child.x, 1)
        self.assertEqual(root.x, 0)
        self.assertEqual(self.game.get_state(), initial)
        self.game.step(4)
        self.assertEqual(self.game.get_state().x, 1)
        self.game.step(4)
        self.assertTrue(self.game.is_goal(self.game.get_state()))
        self.assertEqual(checked_actions(self.game, self.game.get_state()), ())
        with self.assertRaisesRegex(ValueError, "terminal"):
            self.game.step(4)
        self.game.reset(level(), 0)
        self.assertEqual(self.game.get_state(), initial)

    def test_invalid_actions_status_and_levels_are_rejected(self):
        self.game.reset(level(), 0)
        for action in (True, "4", 1, 7):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.game.step(action)
        with patch.object(type(self.game), "get_status", lambda self, state: "won"):
            with self.assertRaisesRegex(TypeError, "GameStatus"):
                self.game.is_terminal(self.game.get_state())
        invalid = level()
        invalid["initial"]["x"] = 999
        with self.assertRaisesRegex(ValueError, "Invalid level"):
            self.game.reset(invalid, 0)
        for actions in ([3, 4], (True,), (8,), (3, 3)):
            with self.subTest(actions=actions), patch.object(type(self.game), "get_actions", lambda self, state: actions):
                with self.assertRaises((ValueError, TypeError)):
                    checked_actions(self.game, self.game.get_state())

    def test_fixed_wrappers_cannot_be_overridden(self):
        for name in ("__init__", "reset", "get_state", "step", "is_goal", "is_terminal", "fingerprint"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, f"Do not override GameBase.{name}"):
                type("Bad", (type(self.game),), {name: lambda self, *args: None})
        self.game.transition = lambda state, action: state
        with self.assertRaisesRegex(TypeError, "replaced on an instance"):
            validate_game(self.game)

    def test_serialization_rejects_incomplete_json_types(self):
        class State(StateBase):
            def to_json(self):
                return self.value
        state = State()
        for value in ({1: "bad"}, {"number": float("nan")}, {"number": float("inf")}, {"tuple": (1, 2)}):
            state.value = value
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                self.game.serialize_state(state)
        state.value = {"x": [1]}
        snapshot = self.game.serialize_state(state)
        snapshot["x"].append(2)
        self.assertEqual(state.value, {"x": [1]})

    def test_impure_transitions_are_rejected_without_committing(self):
        from dataclasses import dataclass
        @dataclass
        class MutableState(StateBase):
            x: int = 0
            def to_json(self):
                return {"x": self.x}
        self.game._current_state = MutableState()
        def impure(self, state, action):
            state.x += 1
            return state
        with patch.object(type(self.game), "get_status", lambda self, state: GameStatus.RUNNING), \
                patch.object(type(self.game), "get_actions", lambda self, state: (4,)), \
                patch.object(type(self.game), "transition", impure):
            with self.assertRaisesRegex(ValueError, "must not mutate"):
                self.game.step(4)
        self.assertEqual(self.game.get_state().x, 0)
        snapshot = self.game.get_state()
        snapshot.x = 99
        self.assertEqual(self.game.get_state().x, 0)

    def test_rule_check_rejects_hidden_session_mutation(self):
        path = Path(self.ctx["inputs"]["2"]) / "game.py"
        text = path.read_text().replace('        if self.is_terminal(state): return state',
                                        '        self._current_state = State(99, state.goal, state.width)\n'
                                        '        if self.is_terminal(state): return state')
        path.write_text(text)
        self.ctx.update(stage=2, work=self.ctx["inputs"]["2"])
        with self.assertRaisesRegex(ValueError, "current session"):
            validate(self.ctx)
