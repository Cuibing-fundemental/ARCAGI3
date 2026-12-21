"""Dominance key for BFS on one fixed VC33 level.

The camera, controls, walls, gravity, capacities, targets, and token identities
are fixed throughout a search. Transfer and bridge outcomes are fixed by the
lengths and token placements. The feedback flag retains the visible state.
Every input spends one move. A shallower visit to this key has at least as
much remaining budget, so dropping deeper visits preserves the shortest win.
"""


def key(state):
    return state.lengths, tuple((token.carrier, token.offset) for token in state.tokens), state.bridge_feedback


def actions(domain, state):
    return domain.search_actions(state)
