"""Deduplicate socket states reached with less remaining budget."""


def key(state):
    # Each input costs one step. Breadth-first traversal reaches an identical
    # set of poses and selection first with at least as much budget remaining.
    return tuple((piece.x, piece.y, piece.turns) for piece in state.pieces), state.selected
