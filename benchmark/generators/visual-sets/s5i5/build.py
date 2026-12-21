"""Build three original three-theme S5I5 courses using the validated pilot protocol."""

from copy import deepcopy
from pathlib import Path

from pipeline_new.actions import encode_click
from pipeline_new.common import load_module, read_json, write_json
from pipeline_new.game_base import transition_outcome

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1] / "visual-pilots" / "s5i5"
AUTHOR = load_module(PILOT / "run_pilot.py")
DOMAIN = load_module(PILOT / "stage2" / "game.py").create_game()

YELLOW, GREEN, BLUE, PINK, FIXED = 11, 14, 9, 7, 15
DOWN, RIGHT, UP, LEFT, STATIC = 0, 1, 2, 3, -1


def rail(x, y, color, direction, length, parent=-1):
    """Describe a rail by its anchor and outward direction."""
    if direction == UP:
        y -= 3 * (length - 1)
    if direction == LEFT:
        x -= 3 * (length - 1)
    return AUTHOR.beam(x, y, color, direction, length, parent)


def tip(beam):
    x, y = beam["x"], beam["y"]
    if beam["direction"] == RIGHT:
        x += 3 * (beam["length"] - 1)
    if beam["direction"] == DOWN:
        y += 3 * (beam["length"] - 1)
    return x, y


def switches(beams, witness):
    """Lay out the required control kinds in a visible cabinet below the rails."""
    actions = {}
    for color, operation in witness:
        actions.setdefault(color, set()).add(operation)
    widgets, selection = [], {}
    for color_index, color in enumerate(dict.fromkeys(beam["color"] for beam in beams)):
        operations = actions.get(color, set())
        x = 5 + 15 * color_index
        if operations & {"+", "-"}:
            widgets.append(AUTHOR.control(x, 51, color))
            selection[color, "+"] = encode_click(x + 9, 54)
            selection[color, "-"] = encode_click(x + 3, 54)
        if "r" in operations:
            widgets.append(AUTHOR.control(x + 3, 42, color, "rotate"))
            selection[color, "r"] = encode_click(x + 6, 45)
    return widgets, selection


def design(identifier, beams, carriers, witness, slack=4):
    widgets, selection = switches(beams, witness)
    payloads = [(*tip(beams[i]), i) for i in carriers]
    map_spec = AUTHOR.board(identifier, beams, payloads, [(62, 59)], widgets, len(witness) + slack)
    problem = DOMAIN.validate_level(map_spec)
    if problem:
        raise ValueError(f"{identifier}: {problem}")
    current = DOMAIN.initial_game(map_spec, 0)
    for index, effect in enumerate(witness):
        outcome = transition_outcome(DOMAIN, current, selection[effect])
        if not set(outcome.events) & {"resize_set", "rotate_set"}:
            raise ValueError(f"{identifier}: witness action {index + 1} blocked by {outcome.events}")
        current = outcome.state
    goals = tuple((p.x, p.y) for p in current.payloads)
    if len(set(goals)) != len(carriers) or any(not 2 <= x <= 59 or not 1 <= y <= 39 for x, y in goals):
        raise ValueError(f"{identifier}: ambiguous or obscured docking positions {goals}")
    map_spec["goals"] = [AUTHOR.marker(x, y, dock=True) for x, y in goals]
    if DOMAIN.is_goal(DOMAIN.initial_game(map_spec, 0)):
        raise ValueError(f"{identifier}: already won")
    return map_spec


def fixed(x, y):
    return rail(x, y, FIXED, STATIC, 1)


def extend(color, count):
    return [(color, "+")] * count


def retract(color, count):
    return [(color, "-")] * count


def rotate(color, count):
    return [(color, "r")] * count


def extension_course(approved):
    return [
        deepcopy(approved["first-extension"]),
        design("a-retreating-deck", [rail(43, 19, YELLOW, LEFT, 6)], [0], retract(YELLOW, 3)),
        design("a-opposed-lanes", [rail(7, 10, YELLOW, RIGHT, 3), rail(53, 15, GREEN, LEFT, 7)],
               [0, 1], extend(YELLOW, 2) + retract(GREEN, 2)),
        design("a-shared-pressure", [rail(9, 9, YELLOW, DOWN, 2), rail(43, 25, YELLOW, LEFT, 2),
                                      rail(32, 38, BLUE, UP, 5)],
               [0, 1, 2], retract(BLUE, 2) + extend(YELLOW, 3)),
        design("a-clear-the-crossing", [rail(8, 20, YELLOW, RIGHT, 8), rail(25, 8, GREEN, DOWN, 2)],
               [0, 1], retract(YELLOW, 3) + extend(GREEN, 3)),
        design("a-offset-truss", [rail(10, 7, YELLOW, RIGHT, 3), rail(10, 27, YELLOW, RIGHT, 4),
                                  rail(51, 36, YELLOW, UP, 3), rail(35, 17, BLUE, LEFT, 6),
                                  fixed(40, 19), fixed(45, 18)],
               [0, 1, 2, 3], extend(YELLOW, 4) + retract(BLUE, 3)),
        design("a-leveling-harbor", [rail(6, 7, YELLOW, RIGHT, 2), rail(6, 18, YELLOW, RIGHT, 4),
                                     rail(6, 30, YELLOW, RIGHT, 6)],
               [0, 1, 2], retract(YELLOW, 5) + extend(YELLOW, 3)),
        design("a-two-way-shoal", [rail(9, 35, YELLOW, UP, 2), rail(20, 35, YELLOW, UP, 5),
                                   rail(31, 35, YELLOW, UP, 7), rail(55, 11, GREEN, LEFT, 5),
                                   rail(55, 23, GREEN, LEFT, 2), fixed(40, 24), fixed(39, 32)],
               [0, 1, 2, 3, 4], retract(YELLOW, 6) + extend(YELLOW, 2) + retract(GREEN, 4) + extend(GREEN, 1)),
    ]


def turning_course(approved):
    return [
        design("b-quarter-turn", [rail(23, 22, YELLOW, RIGHT, 3)], [0], rotate(YELLOW, 1)),
        design("b-half-turn", [rail(32, 21, GREEN, DOWN, 4)], [0], rotate(GREEN, 2)),
        design("b-twin-handles", [rail(15, 20, YELLOW, DOWN, 4), rail(41, 21, GREEN, LEFT, 5)],
               [0, 1], rotate(YELLOW, 2) + rotate(GREEN, 1)),
        design("b-synchronized-wing", [rail(16, 16, BLUE, DOWN, 3), rail(43, 17, BLUE, RIGHT, 2),
                                       rail(30, 36, YELLOW, UP, 4)],
               [0, 1, 2], rotate(BLUE, 1) + extend(BLUE, 2) + retract(YELLOW, 1)),
        design("b-fold-to-clear", [rail(28, 21, YELLOW, RIGHT, 6), fixed(28, 9), fixed(20, 14)],
               [0], retract(YELLOW, 2) + rotate(YELLOW, 2) + extend(YELLOW, 2)),
        deepcopy(approved["swiveling-pair"]),
        design("b-cross-passage", [rail(28, 25, YELLOW, RIGHT, 6), rail(53, 11, GREEN, LEFT, 4),
                                   fixed(28, 13), fixed(19, 13)],
               [0, 1], retract(YELLOW, 2) + rotate(YELLOW, 2) + extend(YELLOW, 2)
               + rotate(GREEN, 2) + retract(GREEN, 2)),
        design("b-double-fold", [rail(17, 20, YELLOW, RIGHT, 6), rail(43, 25, YELLOW, LEFT, 6),
                                  rail(35, 30, BLUE, DOWN, 4), fixed(17, 9), fixed(43, 35)],
               [0, 1, 2], retract(YELLOW, 3) + rotate(YELLOW, 2) + extend(YELLOW, 3)
               + rotate(BLUE, 2) + extend(BLUE, 2)),
    ]


def linked_course(approved):
    return [
        design("c-lifting-joint", [rail(10, 25, YELLOW, RIGHT, 3), rail(19, 25, BLUE, UP, 3, 0)],
               [1], extend(YELLOW, 2)),
        design("c-moving-elbow", [rail(8, 12, YELLOW, RIGHT, 3), rail(17, 12, GREEN, DOWN, 3, 0)],
               [1], extend(YELLOW, 2) + extend(GREEN, 1)),
        deepcopy(approved["paired-extension"]),
        design("c-counterweight", [rail(12, 32, YELLOW, RIGHT, 5), rail(27, 32, GREEN, UP, 4, 0),
                                   rail(27, 20, BLUE, RIGHT, 3, 1)],
               [0, 1, 2], retract(YELLOW, 2) + extend(GREEN, 1) + extend(BLUE, 3)),
        design("c-turning-jib", [rail(24, 27, YELLOW, RIGHT, 3), rail(33, 27, GREEN, DOWN, 3, 0),
                                 rail(43, 8, BLUE, DOWN, 2)],
               [0, 1, 2], rotate(YELLOW, 1) + extend(GREEN, 2) + extend(YELLOW, 1) + extend(BLUE, 3)),
        design("c-branching-crane", [rail(12, 23, YELLOW, RIGHT, 2), rail(18, 23, GREEN, UP, 3, 0),
                                     rail(18, 26, GREEN, DOWN, 3, 0), rail(45, 15, BLUE, LEFT, 2)],
               [0, 1, 2, 3], extend(YELLOW, 3) + extend(GREEN, 2) + extend(BLUE, 3)),
        design("c-folding-chain", [rail(25, 30, YELLOW, RIGHT, 2), rail(31, 30, GREEN, DOWN, 3, 0),
                                    rail(31, 39, BLUE, LEFT, 2, 1)],
               [0, 1, 2], rotate(YELLOW, 1) + extend(YELLOW, 2) + retract(GREEN, 1)
               + rotate(BLUE, 1) + extend(BLUE, 4)),
        design("c-gated-gantry", [rail(22, 23, YELLOW, RIGHT, 5), rail(37, 23, GREEN, DOWN, 2, 0),
                                  rail(37, 29, BLUE, RIGHT, 2, 1), rail(56, 11, PINK, LEFT, 3),
                                  fixed(34, 7), fixed(47, 33), fixed(9, 31)],
               [0, 1, 2, 3], retract(YELLOW, 2) + rotate(YELLOW, 1) + extend(GREEN, 2)
               + rotate(BLUE, 2) + extend(BLUE, 2) + extend(PINK, 2)),
    ]


def main():
    approved = {level["id"]: level for level in read_json(PILOT / "stage5/course.json")["levels"]}
    sets = [
        {"id": "a", "title": "S5I5 · Telescoping Harbor", "levels": extension_course(approved)},
        {"id": "b", "title": "S5I5 · Turning Bays", "levels": turning_course(approved)},
        {"id": "c", "title": "S5I5 · Articulated Gantries", "levels": linked_course(approved)},
    ]
    write_json(ROOT / "sets.json", {"sets": sets})


if __name__ == "__main__":
    main()
