"""Allocate exploration room in the published course's native counter."""
from copy import deepcopy


COUNTERS = {
    "ar25": ("budget",), "cd82": ("budget",), "cn04": ("budget",), "ft09": ("budget",),
    "lp85": ("move_limit",), "ls20": ("step_budget",), "r11l": ("action_limit",),
    "s5i5": ("budget",), "sb26": ("energy",), "sk48": ("limit",), "sp80": ("moves",),
    "tr87": ("puzzle", "budget"), "vc33": ("move_limit",),
}


def input_budget(shortest):
    """Round 2.5 times the verified shortest path up to a whole input."""
    return (5 * shortest + 1) // 2


def playable_level(game, level, shortest, schema):
    result = deepcopy(level)
    path = COUNTERS[game]
    container = result
    for name in path[:-1]:
        container = container[name]
    for name in path:
        schema = schema["properties"][name]
    field = path[-1]
    before = container[field]
    target = input_budget(shortest)
    if game == "ls20" and level["refills"]:
        # Fuel between pickups is part of the puzzle, not a global turn cap.
        target = before
    after = max(schema["minimum"], min(target, schema["maximum"]))
    container[field] = after
    return result, before, after
