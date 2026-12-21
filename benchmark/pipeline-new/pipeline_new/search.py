"""BFS with parent/action nodes and root replay; no state snapshots are retained."""
from __future__ import annotations

from collections import deque
from array import array
import time
from typing import Callable

from .common import digest
from .actions import action_id
from .game_base import GameBase, checked_search_actions


class PrefixTree:
    """Compact parent and depth arrays with one byte per action until a click is stored."""
    def __init__(self):
        self.parents = array("q", [-1])
        self.actions = bytearray([0])  # Root sentinel; not an agent action.
        self.depths = array("I", [0])

    def __len__(self):
        return len(self.actions)

    def append(self, parent, action):
        value = action_id(action)
        if value > 255 and isinstance(self.actions, bytearray):
            self.actions = array("H", iter(self.actions))
        self.parents.append(parent)
        self.actions.append(value)
        self.depths.append(self.depths[parent] + 1)

    @property
    def bytes_per_action(self):
        return self.actions.itemsize if isinstance(self.actions, array) else 1


def action_prefix(nodes: PrefixTree, index: int) -> bytes | tuple[int, ...]:
    reverse = []
    while nodes.parents[index] != -1:
        reverse.append(nodes.actions[index])
        index = nodes.parents[index]
    reverse.reverse()
    if any(action > 6 for action in reverse):
        return tuple(reverse)
    return bytes(reverse)


def _complete_search_actions(domain) -> bool:
    method = getattr(domain, "search_actions", None)
    default = method is None or getattr(method, "__func__", None) is GameBase.search_actions
    return default or getattr(domain, "search_actions_complete", False) is True


def prefix_bfs(domain, level: dict, *, seed=0, max_expansions=250_000,
               max_seconds=600, cancelled: Callable[[], bool] = lambda: False,
               progress: Callable[[dict], None] = lambda value: None) -> dict:
    started = time.monotonic()
    expanded = transitions = replayed = 0
    nodes = PrefixTree()
    queue = deque([0])
    seen: set[str] = set()
    actions_complete = _complete_search_actions(domain)

    def result(status, reason, actions=None):
        width = nodes.bytes_per_action
        return {"status": status, "reason": reason, "actions": actions or b"",
                "expanded_nodes": expanded, "node_count": len(nodes), "unique_states": len(seen),
                "transition_calls": transitions, "root_replay_steps": replayed,
                "elapsed_seconds": round(time.monotonic() - started, 6),
                "action_storage_bytes": len(nodes) * width, "bytes_per_action": width,
                "storage": f"parent_depth_arrays_uint{width * 8}_actions_and_fingerprints_only",
                "search_actions_complete": actions_complete,
                "solution_depth": len(actions) if actions is not None else None,
                "queue_exhausted": reason in {"exhaustive_finite_model", "incomplete_model",
                                              "incomplete_search_actions"}}

    if getattr(domain, "deterministic", False) is not True:
        return result("unknown", "nondeterministic_model")

    def limit():
        if cancelled():
            return "cancelled"
        if time.monotonic() - started >= max_seconds:
            return "time_limit"
        return None

    initial = domain.initial_game(level, seed)
    seen.add(digest(domain.serialize_state(initial)))
    if domain.is_goal(initial):
        return result("candidate", "model_goal", [])
    del initial
    while queue:
        reason = limit()
        if reason:
            return result("unknown", reason)
        if expanded >= max_expansions:
            return result("unknown", "expansion_limit")
        index = queue.popleft()
        # Every expanded node starts from the root, including the root itself.
        state = domain.initial_game(level, seed)
        for action in action_prefix(nodes, index):
            reason = limit()
            if reason:
                return result("unknown", reason)
            state = domain.transition(state, action)
            transitions += 1
            replayed += 1
        expanded += 1
        if not domain.is_terminal(state):
            for action in checked_search_actions(domain, state):
                reason = limit()
                if reason:
                    return result("unknown", reason)
                before = digest(domain.serialize_state(state))
                child = domain.transition(state, action)
                transitions += 1
                if before != digest(domain.serialize_state(state)):
                    return result("unknown", "impure_transition")
                fingerprint = digest(domain.serialize_state(child))
                if fingerprint in seen:
                    del child
                    continue
                seen.add(fingerprint)
                nodes.append(index, action)
                child_id = len(nodes) - 1
                if domain.is_goal(child):
                    return result("candidate", "model_goal", action_prefix(nodes, child_id))
                queue.append(child_id)
                del child
        del state
        if expanded % 1000 == 0:
            progress({"expanded_nodes": expanded, "node_count": len(nodes), "transition_calls": transitions})
    if getattr(domain, "complete_finite_model", False) is not True:
        return result("unknown", "incomplete_model")
    if not actions_complete:
        return result("unknown", "incomplete_search_actions")
    return result("unsolvable", "exhaustive_finite_model")


def rule_coverage(domain, level, actions, seed=0) -> list[str]:
    state = domain.initial_game(level, seed)
    found = set()
    for action in actions:
        from .game_base import transition_outcome
        outcome = transition_outcome(domain, state, action)
        found.update(outcome.events)
        state = outcome.state
    return sorted(found)
