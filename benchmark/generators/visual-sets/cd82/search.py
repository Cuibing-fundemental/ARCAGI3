"""Dominance key for BFS on one fixed CD82 level.

The target, board dimensions, budget, and tool boxes stay fixed throughout a
search. Future paint and movement depend on the panel, station, and swatch.
Each input spends one turn. The earliest visit to the same configuration has
at least as much remaining budget as any later visit, and can execute every
successful continuation of that later visit. Keeping only the earliest visit
therefore preserves shortest solutions.
"""


def key(state):
    return state.panel, state.station, state.selected


def actions(domain, state):
    return domain.search_actions(state)
