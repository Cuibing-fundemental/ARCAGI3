"""Collapse visits with identical geometry, selection and spill attempts."""


def key(state):
    # The first BFS visit has the largest remaining move budget. For equal
    # placements and attempt count, that budget dominates all later visits.
    return state.positions, state.selected, state.failed
