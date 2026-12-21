"""Build three LS20 courses out of distinct corridors, locks, and supply routes."""
from pathlib import Path
import sys

from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
COURSE = HERE.parents[1] / "visual-courses" / "ls20"
sys.path.insert(0, str(COURSE))
from run_course import axis_steps, blocked_except, board


def pixel(cell):
    return tuple(value * 5 for value in cell)


def corridor(*corners):
    return axis_steps(*(pixel(cell) for cell in corners))


def level(name, route, budget, final=(0, 0, 0), *, triggers=(), branches=(), checkpoints=(),
          refills=(), state=(0, 0, 0)):
    floor = corridor(*route)
    for side in branches:
        floor.extend(corridor(*side))
    goals = [(pixel(point), attrs) for point, attrs in (*checkpoints, (route[-1], final))]
    return board(name, pixel(route[0]), state, blocked_except(floor), goals,
                 [(pixel(point), kind) for point, kind in triggers], budget,
                 refills=[pixel(point) for point in refills])


def signal_passages(preserved):
    return [
        preserved,
        level("a02-signal-bend", ((2, 6), (5, 6), (5, 3), (8, 3)), 14, (0, 1, 0),
              triggers=[((5, 5), "color")], branches=[((4, 6), (4, 9))]),
        level("a03-signal-detour", ((2, 8), (2, 5), (7, 5), (7, 3), (9, 3)), 19, (0, 1, 1),
              triggers=[((4, 3), "color"), ((7, 4), "rotation")], branches=[((4, 5), (4, 3))]),
        level("a04-signal-checkpoint", ((2, 9), (8, 9), (8, 6), (3, 6), (3, 3), (6, 3)), 29, (1, 0, 1),
              checkpoints=[((6, 6), (1, 0, 0))], branches=[((5, 9), (5, 11))],
              triggers=[((5, 11), "shape"), ((3, 4), "rotation")]),
        level("a05-signal-fork", ((9, 10), (3, 10), (3, 7), (9, 7), (9, 4), (3, 4)), 35, (1, 1, 1),
              checkpoints=[((7, 7), (1, 0, 0))], branches=[((6, 10), (6, 11)), ((6, 4), (6, 2))],
              triggers=[((6, 11), "shape"), ((6, 2), "color"), ((9, 5), "rotation")]),
        level("a06-signal-relay", ((2, 10), (10, 10), (10, 7), (2, 7), (2, 4), (10, 4)), 22, (1, 1, 1),
              checkpoints=[((9, 7), (1, 0, 0))], branches=[((5, 10), (5, 11)), ((5, 4), (5, 2))],
              triggers=[((5, 11), "shape"), ((5, 2), "color"), ((2, 5), "rotation")], refills=[(5, 7)]),
        level("a07-signal-exchange", ((2, 10), (10, 10), (10, 7), (2, 7), (2, 4), (10, 4), (10, 1), (4, 1)),
              22, (1, 1, 2), checkpoints=[((9, 7), (1, 0, 0)), ((8, 4), (1, 1, 1))],
              triggers=[((5, 11), "shape"), ((6, 6), "color"), ((4, 4), "rotation"), ((8, 1), "rotation")],
              branches=[((5, 10), (5, 11)), ((6, 7), (6, 6))], refills=[(7, 7), (10, 2)]),
    ]


def gatehouse_rings(preserved):
    return [
        level("b01-gatehouse-entry", ((3, 8), (3, 5), (6, 5)), 10, (0, 0, 1),
              triggers=[((3, 7), "rotation")]),
        level("b02-gatehouse-circuit", ((3, 8), (3, 4), (8, 4), (8, 6)), 17, (0, 1, 0),
              branches=[((5, 4), (5, 7), (7, 7), (7, 6), (8, 6))], triggers=[((6, 4), "color")]),
        level("b03-gatehouse-arches", ((8, 9), (3, 9), (3, 5), (7, 5), (7, 2)), 21, (1, 0, 1),
              checkpoints=[((4, 5), (1, 0, 0))], triggers=[((6, 9), "shape"), ((7, 4), "rotation")],
              branches=[((5, 9), (5, 7), (7, 7), (7, 9))]),
        preserved,
        level("b05-gatehouse-crossing", ((2, 10), (9, 10), (9, 5), (6, 5), (6, 2), (2, 2)), 31, (1, 1, 1),
              checkpoints=[((9, 6), (1, 1, 0))], triggers=[((5, 10), "shape"), ((9, 11), "color"), ((6, 3), "rotation")],
              branches=[((9, 10), (9, 11)), ((5, 10), (5, 7), (8, 7), (9, 7))]),
        level("b06-gatehouse-annex", ((2, 10), (10, 10), (10, 6), (3, 6), (3, 2), (10, 2)), 20, (1, 1, 1),
              checkpoints=[((7, 6), (1, 0, 0))], triggers=[((3, 10), "shape"), ((6, 7), "color"), ((3, 4), "rotation")],
              branches=[((6, 6), (6, 7)), ((8, 2), (8, 4), (10, 4), (10, 2))], refills=[(9, 6)]),
        level("b07-gatehouse-crown", ((2, 10), (10, 10), (10, 7), (2, 7), (2, 3), (10, 3), (10, 1)),
              19, (2, 1, 1), checkpoints=[((8, 7), (1, 0, 0)), ((6, 3), (2, 1, 1))],
              triggers=[((5, 11), "shape"), ((5, 7), "shape"), ((2, 5), "color"), ((3, 3), "rotation")],
              branches=[((5, 10), (5, 11)), ((7, 3), (7, 1), (10, 1)), ((3, 10), (3, 9))],
              refills=[(10, 8), (2, 4)]),
    ]


def supply_junctions(preserved):
    return [
        level("c01-supply-foyer", ((2, 7), (4, 7), (4, 5), (6, 5)), 11, (1, 0, 0),
              triggers=[((4, 7), "shape")]),
        level("c02-supply-outlet", ((8, 9), (5, 9), (5, 5), (2, 5)), 15, (0, 1, 1),
              triggers=[((6, 9), "color"), ((5, 6), "rotation")], branches=[((5, 7), (8, 7))]),
        level("c03-supply-siding", ((2, 10), (2, 4), (6, 4), (6, 7), (9, 7)), 13, (1, 1, 0),
              checkpoints=[((5, 4), (1, 0, 0))], triggers=[((2, 6), "shape"), ((6, 6), "color")],
              refills=[(6, 4)], branches=[((4, 4), (4, 2))]),
        level("c04-supply-overpass", ((9, 10), (3, 10), (3, 6), (9, 6), (9, 2), (3, 2)), 16, (1, 1, 1),
              checkpoints=[((5, 6), (1, 0, 0))], triggers=[((4, 10), "shape"), ((9, 4), "color"), ((6, 2), "rotation")],
              refills=[(8, 6)], branches=[((5, 10), (5, 8)), ((7, 6), (7, 4))]),
        level("c05-supply-waystation", ((2, 10), (10, 10), (10, 6), (2, 6), (2, 3), (9, 3)),
              18, (1, 1, 1), checkpoints=[((9, 6), (0, 1, 0))], triggers=[((5, 9), "color"), ((2, 5), "shape"), ((6, 3), "rotation")],
              branches=[((5, 10), (5, 9)), ((7, 6), (7, 8)), ((4, 3), (4, 1))], refills=[(10, 7)]),
        preserved,
        level("c07-supply-double-cross", ((10, 10), (2, 10), (2, 7), (10, 7), (10, 4), (2, 4), (2, 1), (9, 1)),
              18, (2, 2, 1), checkpoints=[((6, 7), (1, 1, 0)), ((4, 4), (2, 1, 1))],
              triggers=[((7, 11), "shape"), ((3, 10), "color"), ((10, 6), "shape"),
                        ((7, 4), "rotation"), ((4, 1), "color")],
              branches=[((7, 10), (7, 11)), ((7, 7), (7, 8)), ((6, 4), (6, 3))],
              refills=[(3, 7), (5, 4)]),
    ]


def main():
    saved = read_json(COURSE / "stage5/course.json")["levels"]
    output = [
        {"id": "a", "title": "Signal Passages", "levels": signal_passages(saved[0])},
        {"id": "b", "title": "Gatehouse Rings", "levels": gatehouse_rings(saved[1])},
        {"id": "c", "title": "Supply Junctions", "levels": supply_junctions(saved[2])},
    ]
    write_json(HERE / "sets.json", {"sets": output})


if __name__ == "__main__":
    main()
