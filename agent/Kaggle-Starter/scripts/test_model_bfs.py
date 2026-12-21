"""Tests for the BFS queue capacity."""
import unittest
from model_bfs import search


class Chain:
    initial_state = 0

    def actions(self, state):
        return (1,)

    def transition(self, state, action):
        return state + 1, "win" if state == 9 else "continue"

    def replay(self, actions):
        return len(actions) == 10


class Branch:
    initial_state = 0

    def actions(self, state):
        return (1, 2, 3)

    def transition(self, state, action):
        return state * 3 + action, "continue"

    def replay(self, actions):
        return False


class QueueLimitTests(unittest.TestCase):
    def test_expansions_can_exceed_queue_limit(self):
        result = search(Chain(), max_states=1, max_depth=20, interval=0)
        self.assertEqual(result["status"], "solved")
        self.assertEqual(result["expanded_states"], 10)
        self.assertEqual(result["peak_queue_states"], 1)

    def test_stops_before_exceeding_queue_limit(self):
        result = search(Branch(), max_states=2, max_depth=20, interval=0)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "queue_limit")
        self.assertEqual(result["peak_queue_states"], 2)
        self.assertEqual(result["visited_states"], 3)


if __name__ == "__main__":
    unittest.main()
