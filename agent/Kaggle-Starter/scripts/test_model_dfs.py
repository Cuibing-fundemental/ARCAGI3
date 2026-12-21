"""Tests for bounded model-based depth-first search."""
import unittest
from enum import Enum

from model_dfs import search
from model_bfs import search as bfs_search


class Graph:
    initial_state = 'start'

    def __init__(self, verify=True):
        self.verify = verify
        self.edges = {
            'start': [('long', 'a'), ('short', 'b')],
            'a': [('cycle', 'start'), ('next', 'c')],
            'c': [('finish', 'win')],
            'b': [('finish', 'win')],
        }

    def actions(self, state):
        return [action for action, _ in self.edges.get(state, ())]

    def transition(self, state, action):
        target = dict(self.edges[state])[action]
        return target, 'win' if target == 'win' else 'continue'

    def replay(self, actions):
        return self.verify and actions in (['long', 'next', 'finish'], ['short', 'finish'])


class SearchTests(unittest.TestCase):
    def test_all_search_modes_exclude_actions_six_and_seven(self):
        class Action(Enum):
            SIX = 6
            SEVEN = 7

        class Model:
            initial_state = 'start'

            def actions(self, state):
                return (6, Action.SIX, 7, Action.SEVEN, 5)

            def transition(self, state, action):
                if action != 5:
                    raise AssertionError(f'Forbidden action reached transition: {action}')
                return 'win', 'win'

            def replay(self, actions):
                return actions == [5]

        for mode in ('bfs', 'dls', 'iddfs'):
            with self.subTest(mode=mode):
                result = (bfs_search(Model(), 100, 2, 0) if mode == 'bfs'
                          else search(Model(), 100, 2, 0, mode))
                self.assertEqual(result['actions'], [5])
                self.assertTrue(result['replay_verified'])

    def test_iddfs_finds_shortest_solution_despite_long_first_branch(self):
        result = search(Graph(), 100, 4, 0, 'iddfs', depth_step=1)
        self.assertEqual(result['actions'], ['short', 'finish'])
        self.assertTrue(result['replay_verified'])

    def test_iddfs_uses_ten_step_limits_and_respects_maximum(self):
        class Chain:
            initial_state = 0

            def actions(self, state):
                return (1,)

            def transition(self, state, action):
                return state + 1, 'win' if state + 1 == 13 else 'continue'

            def replay(self, actions):
                return len(actions) == 13

        result = search(Chain(), 100, 25, 0, 'iddfs')
        self.assertEqual((result['previous_completed_limit'], result['depth_limit'],
                          result['solution_depth']), (10, 20, 13))
        result = search(Chain(), 100, 15, 0, 'iddfs')
        self.assertEqual(result['depth_limit'], 15)

    def test_dls_follows_depth_first_order(self):
        result = search(Graph(), 100, 3, 0, 'dls')
        self.assertEqual(result['actions'], ['long', 'next', 'finish'])

    def test_limits_and_replay_failure(self):
        self.assertEqual(search(Graph(), 100, 1, 0, 'iddfs')['reason'], 'depth_limit')
        self.assertEqual(search(Graph(), 1, 3, 0, 'dls')['reason'], 'state_limit')
        self.assertEqual(search(Graph(False), 100, 3, 0, 'dls')['reason'], 'engine_replay_mismatch')

    def test_no_solution_after_cycle_pruning(self):
        model = Graph()
        model.edges = {'start': [('next', 'a')], 'a': [('cycle', 'start')]}
        self.assertEqual(search(model, 100, 4, 0, 'iddfs')['reason'],
                         'search_exhausted_without_proof')


if __name__ == '__main__':
    unittest.main()
