"""Contract failures must be detected before generated game rules execute."""
from pathlib import Path
import tempfile
import unittest

from pipeline_new.common import ROOT, load_module
from pipeline_new.game_base import (GameBase, StateBase, action_available, checked_actions,
                                    checked_search_actions, encode_click, validate_game)
from pipeline_new.validation import check_domain_source


class GameBaseTests(unittest.TestCase):
    def test_incomplete_implementations_are_abstract(self):
        class PartialDomain(GameBase):
            def initial_game(self, level, seed):
                return None

        class PartialState(StateBase):
            pass

        for cls in (GameBase, StateBase, PartialDomain, PartialState):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(TypeError, "abstract"):
                cls()

    def test_property_overrides_fail_at_class_definition(self):
        with self.assertRaisesRegex(TypeError, "get_actions must be an instance method"):
            class BadDomain(GameBase):
                @property
                def get_actions(self):
                    return [1]

        with self.assertRaisesRegex(TypeError, "to_json must be an instance method"):
            class BadState(StateBase):
                @property
                def to_json(self):
                    return {}
        with self.assertRaisesRegex(TypeError, "deterministic must be a boolean class attribute"):
            class BadMetadata(GameBase):
                @property
                def deterministic(self):
                    return True

    def test_wrong_parameters_fail_at_class_definition(self):
        with self.assertRaisesRegex(TypeError, r"transition must have signature \(self, state, action\)"):
            class BadDomain(GameBase):
                def transition(self, state):
                    return state

        with self.assertRaisesRegex(TypeError, r"initial_game must have signature \(self, level, seed\)"):
            class WrongNames(GameBase):
                def initial_game(self, map_data, seed):
                    return None

    def test_asynchronous_and_generator_methods_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "return a value synchronously"):
            class AsyncDomain(GameBase):
                async def transition(self, state, action):
                    return state

        with self.assertRaisesRegex(TypeError, "return a value synchronously"):
            class GeneratorState(StateBase):
                def to_json(self):
                    yield {}

    def test_serialization_wrapper_cannot_be_replaced(self):
        with self.assertRaisesRegex(TypeError, "Do not override GameBase.serialize_state"):
            class BadDomain(GameBase):
                def serialize_state(self, state):
                    return {}

    def test_scaffold_obeys_contract_without_pretending_to_implement_a_game(self):
        path = ROOT / "templates" / "game.py"
        check_domain_source(path)
        module = load_module(path)
        domain = validate_game(module.create_game())
        self.assertIsInstance(domain, GameBase)
        self.assertFalse(domain.complete_finite_model)
        with self.assertRaisesRegex(NotImplementedError, "initial state construction"):
            domain.initial_game({}, 0)
        with self.assertRaisesRegex(TypeError, "states must inherit StateBase"):
            domain.serialize_state({})

    def test_only_the_engine_independent_contract_import_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.py"
            path.write_text("from pipeline_new.game_base import GameBase, GameStatus, StateBase, Action, LevelSpec, JSONValue\n")
            check_domain_source(path)
            path.write_text("import pipeline_new.game_base\n")
            check_domain_source(path)
            path.write_text("from pipeline_new.secrets import Credentials\n")
            with self.assertRaisesRegex(ValueError, "engine-independent"):
                check_domain_source(path)
            path.write_text("from pipeline_new.game_base import inspect\n")
            with self.assertRaisesRegex(ValueError, "Import only"):
                check_domain_source(path)


    def test_coordinate_game_requires_search_representatives(self):
        with self.assertRaisesRegex(TypeError, "coordinate game must implement search_actions"):
            class MissingSearchActions(GameBase):
                coordinate_clicks = True

    def test_available_clicks_are_independent_of_search_representatives(self):
        class CoordinateDomain:
            coordinate_clicks = True

            def get_actions(self, state):
                return () if state else (6, 7)

            def is_terminal(self, state):
                return state

            def search_actions(self, state):
                return () if state else (encode_click(5, 6), 7)

        model = CoordinateDomain()
        self.assertEqual(checked_actions(model, False), (6, 7))
        self.assertEqual(checked_search_actions(model, False), (encode_click(5, 6), 7))
        self.assertTrue(action_available(model, False, encode_click(63, 63)))
        self.assertFalse(action_available(model, False, 6))
        self.assertFalse(action_available(model, False, True))
        self.assertFalse(action_available(model, False, 5))
        self.assertFalse(action_available(model, True, encode_click(5, 6)))
        self.assertEqual(checked_search_actions(model, True), ())

    def test_coordinate_search_validates_concrete_stable_unique_actions(self):
        from unittest.mock import Mock

        click = encode_click(1, 2)
        model = Mock(coordinate_clicks=True)
        model.get_actions.return_value = (6,)
        model.is_terminal.return_value = False
        for actions, error, message in [
            ([click], TypeError, "tuple of integer"),
            ((True,), TypeError, "tuple of integer"),
            ((click, click), ValueError, "duplicate"),
            ((6,), ValueError, "concrete available"),
            ((7,), ValueError, "concrete available"),
        ]:
            with self.subTest(actions=actions), self.assertRaisesRegex(error, message):
                model.search_actions.return_value = actions
                checked_search_actions(model, None)
        model.search_actions.side_effect = [(click,), (encode_click(2, 2),)]
        with self.assertRaisesRegex(ValueError, "stable ordered tuple"):
            checked_search_actions(model, None)

    def test_legacy_domain_can_use_discrete_six(self):
        class LegacyDomain:
            def get_actions(self, state):
                return (6, 7)

            def is_terminal(self, state):
                return False

        model = LegacyDomain()
        self.assertEqual(checked_search_actions(model, None), (6, 7))
        self.assertTrue(action_available(model, None, 6))
        self.assertFalse(action_available(model, None, encode_click(0, 0)))
