import unittest

from pipeline_new.actions import encode_click
from pipeline_new.common import load_module
from pipeline_new.search import PrefixTree, action_prefix, prefix_bfs
from .fixtures import DOMAIN_CODE, level
from pathlib import Path
import tempfile


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); path = Path(self.temp.name) / "game.py"
        path.write_text(DOMAIN_CODE); self.domain = load_module(path).create_game()
    def tearDown(self): self.temp.cleanup()

    def test_shortest_path_and_root_replay(self):
        original = self.domain.initial_game
        roots = []
        def initial(*args): roots.append(1); return original(*args)
        self.domain.initial_game = initial
        result = prefix_bfs(self.domain, level(width=5))
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["actions"], bytes([4]) * 4)
        self.assertEqual(result["solution_depth"], 4)
        self.assertFalse(result["queue_exhausted"])
        self.assertGreater(result["root_replay_steps"], 0)
        self.assertEqual(len(roots), result["expanded_nodes"] + 1)
        tree = PrefixTree(); tree.append(0, 6)
        self.assertIsInstance(tree.actions, bytearray)
        self.assertEqual(len(tree.actions), 2)
        self.assertEqual(result["bytes_per_action"], 1)
        self.assertEqual(result["action_storage_bytes"], result["node_count"])
        self.assertNotIn("states", result)

    def test_cycles_are_deduplicated_and_exhaustion_is_qualified(self):
        self.domain.is_goal = lambda state: False
        self.domain.is_terminal = lambda state: False
        result = prefix_bfs(self.domain, level())
        self.assertEqual(result["status"], "unsolvable")
        self.assertTrue(result["queue_exhausted"])
        self.assertIsNone(result["solution_depth"])
        self.assertEqual(result["unique_states"], 3)
        self.domain.complete_finite_model = False
        self.assertEqual(prefix_bfs(self.domain, level())["status"], "unknown")

    def test_limits_and_nondeterminism(self):
        limited = prefix_bfs(self.domain, level(), max_expansions=0)
        self.assertEqual(limited["reason"], "expansion_limit")
        self.assertFalse(limited["queue_exhausted"])
        self.assertEqual(prefix_bfs(self.domain, level(), cancelled=lambda: True)["reason"], "cancelled")
        self.assertEqual(prefix_bfs(self.domain, level(), max_seconds=0)["reason"], "time_limit")
        self.domain.deterministic = False
        self.assertEqual(prefix_bfs(self.domain, level())["status"], "unknown")

    def test_impure_transition_is_rejected(self):
        class Bad:
            deterministic = True
            complete_finite_model = True
            initial_game = lambda self, level, seed: {"x": 0}
            serialize_state = lambda self, state: state
            is_goal = lambda self, state: False
            is_terminal = lambda self, state: False
            get_actions = lambda self, state: (1,)
            def transition(self, state, action): state["x"] += 1; return state
        self.assertEqual(prefix_bfs(Bad(), {})["reason"], "impure_transition")

    def test_prefix_preserves_old_edges_when_click_storage_widens(self):
        tree = PrefixTree()
        tree.append(0, 4)
        click = encode_click(63, 37)
        tree.append(1, click)
        self.assertEqual(tree.bytes_per_action, 2)
        self.assertEqual(action_prefix(tree, 1), b"\x04")
        self.assertEqual(action_prefix(tree, 2), (4, click))

    def test_search_replays_only_concrete_click_representatives(self):
        class PointerDomain:
            deterministic = True
            complete_finite_model = True
            coordinate_clicks = True
            search_actions_complete = True

            def initial_game(self, level, seed):
                return 0

            def serialize_state(self, state):
                return state

            def is_goal(self, state):
                return state == 2

            def is_terminal(self, state):
                return self.is_goal(state)

            def get_actions(self, state):
                return () if self.is_terminal(state) else (3, 6)

            def search_actions(self, state):
                return () if self.is_terminal(state) else (encode_click(63, state),)

            def transition(self, state, action):
                if action != encode_click(63, state):
                    raise AssertionError("Search did not replay the advertised click")
                return state + 1

        result = prefix_bfs(PointerDomain(), {})
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["actions"], (encode_click(63, 0), encode_click(63, 1)))
        self.assertEqual(result["solution_depth"], 2)
        self.assertEqual(result["bytes_per_action"], 2)
        self.assertEqual(result["action_storage_bytes"], result["node_count"] * 2)
        self.assertGreater(result["root_replay_steps"], 0)
        self.assertTrue(result["search_actions_complete"])

    def test_queue_exhaustion_requires_declared_custom_search_completeness(self):
        class PartialSearch(type(self.domain)):
            def search_actions(self, state):
                return ()

        class CompleteSearch(PartialSearch):
            search_actions_complete = True

        result = prefix_bfs(PartialSearch(), level())
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "incomplete_search_actions")
        self.assertTrue(result["queue_exhausted"])
        self.assertFalse(result["search_actions_complete"])

        result = prefix_bfs(CompleteSearch(), level())
        self.assertEqual(result["status"], "unsolvable")
        self.assertTrue(result["search_actions_complete"])
