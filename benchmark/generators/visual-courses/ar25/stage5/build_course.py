"""Design two-axis puzzles with the same relay, targets, and visual grammar."""
from copy import deepcopy


def mirrored_targets(shape, pivot, vertical, horizontal):
    actual = {(pivot[0] + x, pivot[1] + y) for x, y in shape}
    upper = actual | {(vertical * 2 - x, y) for x, y in actual}
    return [list(point) for point in sorted(upper | {(x, horizontal * 2 - y) for x, y in upper})]


def board(first, identifier, size, start, start_axes, target, target_axes, horizontal_movable):
    level = deepcopy(first)
    level.update(id=identifier, width=size, height=size, budget=12)
    piece = level["pieces"][0]
    piece["pivot"] = start
    level["axes"] = [
        {"orientation": "vertical", "position": start_axes[0], "movable": True},
        {"orientation": "horizontal", "position": start_axes[1], "movable": horizontal_movable},
    ]
    level["goals"] = mirrored_targets(piece["shape"], target, *target_axes)
    return level


def build(first):
    crossed_rails = board(first, "crossed-rails", 17, [1, 1], [6, 9], [3, 5], [9, 9], False)
    twin_bearings = board(first, "twin-bearings", 14, [1, 2], [4, 8], [4, 4], [7, 7], True)
    return {"title": "AR25 Visual Course - Mirror Bearings", "levels": [first, crossed_rails, twin_bearings]}
