"""Deduplicate centroid states reached with less remaining click budget."""


def key(state):
    # The selected handle and its exact positions determine all successors.
    # A later arrival has fewer clicks and cannot improve an earlier arrival.
    return tuple(group.handles for group in state.groups), state.selected
