"""Build three original six-level courses around the verified socket game."""
from pathlib import Path

from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "visual-pilots" / "cn04"
INK = {"a": 8, "b": 13, "m": 3, " ": -1}
COLORS = (12, 14, 15, 9)

FORK = ((" ++a", "+m+ ", "+++b"), ("a++ ", "m+++", "b+++"))
STAIR = (("++a  ", "+mm+ ", " +++b"), ("a++  ", "+ +++", "++b+ "))
CROOK = (("+ma ", " ++ ", "  + ", "  b "), (" a++", " ++ ", " +  ", " b++"))
COMB = (("++a ", "+m+b", "++++", " +a "), ("a+++", " b++", " ++ ", "a+++"))
RAIL = (("+++++ ", " a++b ", "    ++"), ("++    ", "a++b  ", " +++++"))


def piece(pattern, shell, position, turns=0):
    colors = {**INK, "+": shell}
    return {"position": list(position), "turns": turns,
            "pixels": [[colors[mark] for mark in row] for row in pattern]}


def board(identifier, size, selected, pieces, *, masked=False, background=10, budget=17):
    return {"id": identifier, "width": size[0], "height": size[1], "background": background,
            "budget": budget, "masked": masked, "selected": selected, "pieces": pieces}


def pair(identifier, size, motifs, first, second, *, selected=0, masked=False, background=10):
    return board(identifier, size, selected,
                 [piece(pattern, shell, placement[:2], placement[2])
                  for pattern, shell, placement in zip(motifs, COLORS, (first, second))],
                 masked=masked, background=background)


def segment(first, second, horizontal=True):
    x, y = first
    end_x, end_y = second
    if horizontal:
        return {(i, y) for i in range(min(x, end_x), max(x, end_x) + 1)} | {
            (end_x, j) for j in range(min(y, end_y), max(y, end_y) + 1)}
    return {(x, j) for j in range(min(y, end_y), max(y, end_y) + 1)} | {
        (i, end_y) for i in range(min(x, end_x), max(x, end_x) + 1)}


def plate(edges, shell, shift, turns, horizontal):
    """Draw an authored connector route with a readable grip at the center."""
    ports = {(x, y): mark for x, y, mark in edges}
    route = {(x, y) for x, y in ports}
    for first, second in zip(ports, list(ports)[1:]):
        route |= segment(first, second, horizontal)
    x_min, y_min = (min(axis) for axis in zip(*route))
    x_max, y_max = (max(axis) for axis in zip(*route))
    grip_x = (x_min + x_max) // 2
    grip_y = (y_min + y_max) // 2
    if x_min == x_max:
        route.add((grip_x + 1, grip_y))
        x_max += 1
    if y_min == y_max:
        route.add((grip_x, grip_y + 1))
        y_max += 1
    pixels = [[INK[ports[x, y]] if (x, y) in ports else shell if (x, y) in route else -1
               for x in range(x_min, x_max + 1)] for y in range(y_min, y_max + 1)]
    return {"position": [x_min + shift[0], y_min + shift[1]], "turns": turns, "pixels": pixels}


def circuit(identifier, size, nodes, connections, displacements, *, selected=0, background=2, masked=False):
    pieces = [
        plate([nodes[index] for index in indexes], COLORS[i], placement[:2], placement[2], i % 2 == 0)
        for i, (indexes, placement) in enumerate(zip(connections, displacements, strict=True))
    ]
    return board(identifier, size, selected, pieces, background=background, masked=masked)


def main():
    first, turn, three = read_json(PILOT / "stage5/course.json")["levels"]
    stair_bridge = (
        [(2, 2, "a"), (2, 4, "a"), (5, 3, "b"), (6, 5, "b")],
        [(0, 1), (0, 1, 2, 3), (2, 3)],
    )
    side_bridge = (
        [(2, 2, "a"), (3, 4, "a"), (6, 2, "b"), (7, 3, "b")],
        [(0, 1), (0, 1, 2, 3), (2, 3)],
    )
    triangle = (
        [(3, 2, "a"), (5, 3, "b"), (3, 6, "b")],
        [(0, 2), (0, 1), (2, 1)],
    )
    triangle_long = (
        [(2, 2, "a"), (6, 3, "b"), (4, 6, "b")],
        [(0, 2), (0, 1), (2, 1)],
    )
    corner_loop = (
        [(3, 2, "a"), (5, 4, "b"), (2, 6, "b")],
        [(0, 2), (0, 1), (2, 1)],
    )
    square = (
        [(3, 2, "a"), (6, 3, "b"), (7, 6, "a"), (3, 5, "b")],
        [(0, 1), (1, 2), (2, 3), (3, 0)],
    )
    kite = (
        [(2, 2, "b"), (6, 2, "a"), (7, 5, "b"), (3, 6, "a")],
        [(0, 1), (1, 2), (2, 3), (3, 0)],
    )

    sets = [
        {"id": "a", "title": "Joining Bench", "levels": [
            first,
            pair("fork-and-shoulder", (11, 8), FORK, (0, 1, 0), (5, 2, 0)),
            pair("comb-lock", (11, 9), COMB, (0, 2, 0), (5, 3, 0)),
            pair("offset-stair", (11, 9), STAIR, (0, 2, 0), (5, 4, 0)),
            circuit("stair-bridge", (9, 9), *stair_bridge, [(-2, 0, 0), (0, 0, 0), (1, 1, 3)]),
            circuit("three-angle-frame", (9, 9), *triangle, [(-2, 0, 0), (0, 0, 0), (2, 1, 3)]),
        ]},
        {"id": "b", "title": "Turning Jig", "levels": [
            pair("turning-fork", (10, 8), FORK, (1, 2, 3), (5, 2, 0), background=2),
            pair("crook-turn", (10, 8), CROOK, (1, 1, 3), (4, 1, 0), background=2),
            turn,
            pair("offset-mitre", (11, 9), STAIR, (1, 0, 3), (6, 1, 0), background=2),
            pair("reverse-rail", (11, 9), RAIL, (0, 1, 2), (4, 2, 0), background=2),
            circuit("three-jig", (9, 9), *triangle_long, [(-2, 0, 3), (0, 0, 0), (1, 1, 3)]),
        ]},
        {"id": "c", "title": "Circuit Rings", "levels": [
            pair("double-rail", (11, 8), RAIL, (1, 1, 0), (4, 2, 0), background=4),
            circuit("circuit-link", (9, 8), *side_bridge, [(-1, 0, 0), (0, 0, 0), (1, 0, 3)], background=4),
            three,
            circuit("covered-corners", (9, 9), *corner_loop, [(-2, 1, 0), (0, 0, 0), (1, 1, 3)],
                    background=10, masked=True),
            circuit("four-corner-ring", (10, 9), *square, [(-1, 0, 0), (0, 0, 0), (1, 1, 0), (-1, 0, 3)],
                    background=4),
            circuit("kite-ring", (10, 9), *kite, [(-2, 1, 0), (0, 0, 0), (1, 1, 0), (0, 0, 3)],
                    background=10, masked=True),
        ]},
    ]
    write_json(HERE / "sets.json", {"sets": sets})


if __name__ == "__main__":
    main()
