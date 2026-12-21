"""Author 24 relay puzzles from independent placements and projected goals."""
from pathlib import Path

from pipeline_new.common import load_module, read_json, write_json


HERE = Path(__file__).resolve().parent
COURSE = HERE.parents[1] / "visual-courses" / "ar25"
GAME = load_module(COURSE / "stage2/game.py").create_game()
UP, DOWN, LEFT, RIGHT = range(1, 5)
DOT = ((0, 0),)
BAR = ((0, 0), (0, 1), (0, 2))
DOMINO = ((0, 0), (1, 0))
ELBOW = ((0, 0), (1, 0), (1, 1))
LONG_ELBOW = ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2))
FORK = ((0, 0), (1, 0), (2, 0), (1, 1))
STAIR = ((0, 0), (0, 1), (1, 1), (1, 2))


def piece(pivot, shape, *, fixed=False):
    return {"pivot": list(pivot), "shape": [list(point) for point in shape], "fixed": fixed,
            "filter": "both", "spin_axis": "none"}


def axis(orientation, position, movable=False):
    return {"orientation": orientation, "position": position, "movable": movable}


def v(position, movable=False):
    return axis("vertical", position, movable)


def h(position, movable=False):
    return axis("horizontal", position, movable)


def board(identifier, size, pieces, axes, design, budget=16):
    """Use a designer's intended end position to derive exact socket outlines."""
    level = dict(id=identifier, width=size[0], height=size[1], pieces=pieces, axes=axes,
                 goals=[[0, 0]], budget=budget, undo=False)
    state = GAME.initial_game({**level, "goals": [[-100, -100]]}, 0)
    for command in design:
        if isinstance(command, int):
            state = GAME.transition(state, command)
        else:
            state = next(changed for action in GAME.search_actions(state) if action >= 4096
                         for changed in (GAME.transition(state, action),)
                         if changed.controls[changed.selected] == command)
    footprint = state.occupancy() | state.reflections()
    if state.allowance == 0 or not footprint:
        raise ValueError(f"Invalid design path for {identifier}")
    level["goals"] = [list(point) for point in sorted(footprint)]
    if issues := GAME.validate_level(level):
        raise ValueError(f"{identifier}: {issues}")
    return level


def build():
    old = {level["id"]: level for level in read_json(COURSE / "stage5/course.json")["levels"]}
    a = [
        board("first-footprint", (8, 8), [piece((2, 3), ELBOW)], [], [RIGHT]),
        board("paired-offsets", (11, 9), [piece((1, 2), DOMINO)], [v(5)], [DOWN, RIGHT]),
        board("perpendicular-touch", (11, 11), [piece((2, 1), ELBOW)], [h(5)], [RIGHT, DOWN, DOWN]),
        board("parallel-forks", (13, 10), [piece((1, 2), FORK)], [v(6)], [DOWN, DOWN, RIGHT, RIGHT]),
        board("turning-the-corner", (15, 13), [piece((1, 1), STAIR)], [v(7), h(6)],
              [RIGHT, RIGHT, DOWN, DOWN, DOWN]),
        board("four-pronged-shadows", (15, 13), [piece((1, 1), LONG_ELBOW)], [v(7), h(6)],
              [RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN]),
        board("adjustable-bearing", (17, 13), [piece((2, 1), STAIR)], [v(6, True)],
              [RIGHT, RIGHT, DOWN, DOWN, ("axis", 0), RIGHT, RIGHT]),
        old["twin-sockets"],
    ]
    b = [
        board("one-rail", (9, 8), [piece((2, 2), ELBOW, fixed=True)], [v(4, True)], [RIGHT]),
        board("short-traverse", (10, 11), [piece((3, 1), DOMINO, fixed=True)], [h(3, True)], [DOWN, DOWN]),
        board("three-unit-throw", (15, 9), [piece((1, 3), STAIR, fixed=True)], [v(4, True)], [RIGHT] * 3),
        board("downstream-mirror", (11, 19), [piece((2, 1), FORK, fixed=True)], [h(4, True)], [DOWN] * 4),
        board("rails-in-series", (15, 15), [piece((2, 2), ELBOW, fixed=True)], [v(4, True), h(4, True)],
              [RIGHT, RIGHT, ("axis", 1), DOWN, DOWN]),
        board("fork-turnout", (17, 17), [piece((1, 2), FORK, fixed=True)], [v(5, True), h(4, True)],
              [RIGHT, RIGHT, RIGHT, ("axis", 1), DOWN, DOWN]),
        board("long-throw", (19, 19), [piece((2, 2), LONG_ELBOW, fixed=True)], [v(4, True), h(5, True)],
              [RIGHT, RIGHT, RIGHT, RIGHT, ("axis", 1), DOWN, DOWN, DOWN]),
        old["crossed-rails"],
    ]
    c = [
        board("twin-relay", (10, 8), [piece((1, 2), DOMINO), piece((6, 4), BAR)], [],
              [RIGHT, ("piece", 1), UP]),
        board("shared-uplink", (12, 10), [piece((1, 1), ELBOW), piece((7, 6), DOMINO)], [h(4)],
              [RIGHT, DOWN, ("piece", 1), RIGHT]),
        board("staggered-sockets", (13, 11), [piece((1, 1), FORK), piece((8, 2), BAR)], [v(6)],
              [DOWN, DOWN, ("piece", 1), RIGHT, DOWN]),
        board("asymmetric-links", (13, 12), [piece((1, 1), FORK), piece((8, 2), STAIR)], [h(5)],
              [DOWN, DOWN, RIGHT, ("piece", 1), RIGHT, DOWN]),
        board("relay-quadrants", (15, 15), [piece((1, 1), STAIR), piece((5, 2), DOT)], [v(7), h(7)],
              [DOWN, RIGHT, DOWN, ("piece", 1), RIGHT, DOWN, DOWN]),
        board("paired-bearings", (15, 15), [piece((1, 1), ELBOW), piece((6, 1), BAR)], [v(7), h(7)],
              [DOWN, RIGHT, DOWN, DOWN, ("piece", 1), DOWN, DOWN, DOWN]),
        board("rail-relay", (17, 15), [piece((1, 1), FORK), piece((5, 1), BAR)], [v(9), h(7)],
              [DOWN, DOWN, RIGHT, DOWN, ("piece", 1), DOWN, RIGHT, DOWN, DOWN]),
        old["twin-bearings"],
    ]
    sets = [dict(id=identifier, title=title, levels=levels) for identifier, title, levels in (
        ("a", "Mirror Bearings", a), ("b", "Rail Mechanisms", b), ("c", "Relay Teams", c))]
    write_json(HERE / "sets.json", {"sets": sets})


if __name__ == "__main__":
    build()
