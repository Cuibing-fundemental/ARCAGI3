"""Nominal adapter contracts and the real ARC engine lifecycle."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline_new.common import ROOT, load_module
from pipeline_new.adapter_base import AdapterBase, validate_adapter
from pipeline_new.game_base import GameStatus, decode_click, encode_click, validate_game
from pipeline_new.runtime import checked_game, load_adapter, load_game, validate
from .fixtures import level, prepare


class AdapterBaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ctx = prepare(Path(self.temp.name))
        self.model = load_game(self.ctx)
        self.module = load_adapter(self.ctx)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_hooks_and_wrong_method_kinds_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "abstract"):
            AdapterBase(self.model, [level()])
        with self.assertRaisesRegex(TypeError, "render_state must be an instance method"):
            class Bad(AdapterBase):
                @property
                def render_state(self):
                    return []
        with self.assertRaisesRegex(TypeError, "from_arc_action must have signature"):
            class Bad(AdapterBase):
                def from_arc_action(self, action):
                    return 1
        with self.assertRaisesRegex(TypeError, "synchronously"):
            class Bad(AdapterBase):
                async def to_arc_action(self, action):
                    return None

    def test_lifecycle_overrides_and_instance_replacements_are_rejected(self):
        for name in ("__init__", "step", "snapshot", "on_set_level", "perform_action", "handle_reset", "full_reset"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, f"Do not override AdapterBase.{name}"):
                type("Bad", (self.module.Adapter,), {name: lambda self, *args: None})
        adapter = self.module.create_adapter(self.model, [level()], 0)
        adapter.snapshot = lambda: {}
        with self.assertRaisesRegex(TypeError, "replaced on an instance"):
            validate_adapter(adapter)

    def test_factory_requires_inheritance_and_exact_signature(self):
        path = Path(self.ctx["inputs"]["3"]) / "adapter.py"
        path.write_text("def create_adapter(game, levels, seed): return object()\n")
        with self.assertRaisesRegex(ValueError, "must return an instance of.*AdapterBase"):
            checked_game(load_adapter(self.ctx), self.model, [level()], 0)
        path.write_text("def create_adapter(domain, levels, seed): return None\n")
        with self.assertRaisesRegex(ValueError, "factory must have signature"):
            load_adapter(self.ctx)
        path.write_text("def create_game(game, levels, seed): return None\n")
        with self.assertRaisesRegex(ValueError, "must export create_adapter"):
            load_adapter(self.ctx)

    def test_real_engine_uses_one_transition_and_reset_uses_none(self):
        from arcengine import ARCBaseGame, ActionInput, GameAction
        adapter = checked_game(self.module, self.model, [level()], 0)
        self.assertIs(type(adapter).perform_action, ARCBaseGame.perform_action)
        self.assertEqual(adapter._available_actions, [3, 4])
        with patch.object(adapter.game_model, "transition", wraps=adapter.game_model.transition) as transition:
            frame = adapter.perform_action(adapter.to_arc_action(4), raw=True)
            self.assertEqual(transition.call_count, 1)
            self.assertEqual(len(frame.frame), 1)
            self.assertEqual(adapter.get_state().x, 1)
            transition.reset_mock()
            reset = adapter.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            self.assertEqual(transition.call_count, 0)
            self.assertEqual(len(reset.frame), 1)
            self.assertEqual(adapter.get_state().x, 0)
            self.assertEqual(adapter._score, 0)

    def test_stage_check_covers_fifth_and_sixth_available_actions(self):
        game_path = Path(self.ctx['inputs']['2']) / 'game.py'
        game_path.write_text(game_path.read_text().replace('(3, 4)', '(1, 2, 3, 4, 5, 6)'))
        adapter_path = Path(self.ctx['inputs']['3']) / 'adapter.py'
        original = adapter_path.read_text()
        self.ctx.update(stage=3, work=self.ctx['inputs']['3'])
        for broken_action in (5, 6):
            with self.subTest(action=broken_action):
                adapter_path.write_text(original.replace('GameAction.from_id(action)',
                    f'GameAction.from_id(4 if action == {broken_action} else action)'))
                with self.assertRaisesRegex(ValueError, 'ARC action mapping differs'):
                    validate(self.ctx)

    def test_course_input_limits_count_noops_and_restart_on_level_entry(self):
        from arcengine import ActionInput, GameAction

        adapter = self.module.create_adapter(self.model, [level("first", 2), level("second", 3)], 0)
        adapter.set_level_input_limits([1, 2])
        left, right = adapter.to_arc_action(3), adapter.to_arc_action(4)
        adapter.perform_action(left, raw=True)
        self.assertEqual(adapter.get_state().x, 0)
        self.assertEqual(adapter._state.value, "GAME_OVER")
        self.assertEqual(adapter.get_actions(), ())
        adapter.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        adapter.perform_action(right, raw=True)
        self.assertTrue(adapter.pending_advance)
        self.assertIn(4, adapter.get_actions())
        adapter.perform_action(right, raw=True)
        self.assertEqual(adapter.level_index, 1)
        self.assertEqual(adapter._state.value, "NOT_FINISHED")
        adapter.perform_action(right, raw=True)
        self.assertEqual(adapter._state.value, "WIN")

    def test_sessions_are_isolated_and_pending_level_actions_are_correct(self):
        maps = [level("first", 2), level("second", 3)]
        first = self.module.create_adapter(self.model, maps, 0)
        second = self.module.create_adapter(self.model, maps, 0)
        first.perform_action(first.to_arc_action(4), raw=True)
        self.assertTrue(first.pending_advance)
        self.assertEqual(first.get_state().x, 1)
        self.assertEqual(second.get_state().x, 0)
        self.assertEqual(first.get_actions(), (3, 4))
        self.assertEqual(second.level_index, 0)
        first.perform_action(first.to_arc_action(4), raw=True)
        self.assertEqual(first.level_index, 1)
        self.assertEqual(first.get_state().x, 1)
        validate_adapter(first)
        validate_game(first.game_model)

    def test_invalid_pixels_and_unavailable_actions_are_rejected(self):
        with patch.object(self.module.Adapter, "render_state", return_value=[[16] * 64 for _ in range(64)]):
            with self.assertRaisesRegex(ValueError, "64x64 integer palette"):
                self.module.create_adapter(self.model, [level()], 0)
        adapter = self.module.create_adapter(self.model, [level()], 0)
        with self.assertRaisesRegex(ValueError, "available game action"):
            adapter.perform_action(adapter.to_arc_action(1), raw=True)

    def test_loss_and_initial_terminal_reset_are_synchronized(self):
        from arcengine import ActionInput, GameAction
        with patch.object(type(self.model), "get_status", lambda self, state: GameStatus.LOST if state.x == 1 else GameStatus.RUNNING):
            adapter = self.module.create_adapter(self.model, [level()], 0)
            adapter.perform_action(adapter.to_arc_action(4), raw=True)
            self.assertEqual(adapter._state.value, "GAME_OVER")
            self.assertEqual(adapter.get_actions(), ())
            adapter.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            self.assertEqual(adapter._state.value, "NOT_FINISHED")
        adapter = self.module.create_adapter(self.model, [level(width=1)], 0)
        self.assertEqual(adapter._state.value, "WIN")
        adapter.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        self.assertEqual(adapter._state.value, "WIN")
        self.assertEqual(adapter._score, 1)

    def test_adapter_scaffold_loads_but_cannot_fake_a_rendered_game(self):
        module = load_module(ROOT / "templates" / "adapter.py")
        with self.assertRaisesRegex(NotImplementedError, "state-consistent"):
            module.create_adapter(self.model, [level()], 0)


    def test_coordinate_roundtrip_and_unenumerated_clicks_use_real_arc_input(self):
        from arcengine import ActionInput, GameAction

        class ClickGame(type(self.model)):
            coordinate_clicks = True

            def get_actions(self, state):
                return () if self.is_terminal(state) else (6,)

            def search_actions(self, state):
                return () if self.is_terminal(state) else (encode_click(0, 0),)

            def transition(self, state, action):
                x, y = decode_click(action)
                direction = 4 if x > 0 and y > 0 else 3
                return super().transition(state, direction)

        class ClickAdapter(AdapterBase):
            render_state = self.module.Adapter.render_state

        adapter = ClickAdapter(ClickGame(), [level("first", 2), level("second", 3)])
        self.assertEqual(adapter._available_actions, [6])
        unenumerated = encode_click(63, 42)
        native = adapter.to_arc_action(unenumerated)
        self.assertEqual(native.id, GameAction.ACTION6)
        self.assertEqual(native.data, {"x": 63, "y": 42})
        self.assertEqual(adapter.from_arc_action(native), unenumerated)
        result = adapter.perform_action(native, raw=True)
        self.assertEqual(result.action_input.data, {"x": 63, "y": 42})
        self.assertTrue(adapter.pending_advance)
        for payload in ({}, {"x": 64, "y": 3}, {"x": "4", "y": 3}, {"x": True, "y": 3}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                adapter.perform_action(ActionInput(id=GameAction.ACTION6, data=payload), raw=True)
            self.assertEqual(adapter.level_index, 0)
        adapter.perform_action(native, raw=True)
        self.assertEqual(adapter.level_index, 1)
        self.assertEqual(adapter.get_state().x, 1)
        adapter.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        self.assertEqual(adapter.level_index, 0)
        self.assertEqual(adapter.get_state().x, 0)

    def test_coordinate_adapters_inherit_action_conversion(self):
        class ClickGame(type(self.model)):
            coordinate_clicks = True

            def search_actions(self, state):
                return (encode_click(1, 1),)

        with self.assertRaisesRegex(TypeError, "Coordinate games must inherit AdapterBase"):
            self.module.create_adapter(ClickGame(), [level()], 0)
