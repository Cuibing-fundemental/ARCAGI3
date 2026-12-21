"""Author three distinct SP80 workshops using the accepted map protocol."""
from pathlib import Path

from pipeline_new.common import ROOT, load_module, read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = ROOT / ".local/visual-pilots/sp80"
TOOLS = load_module(PILOT / "run_sp80.py")
ACCEPTED = {level["id"]: level for level in read_json(PILOT / "stage5/course.json")["levels"]}


def layout(identifier, size, sources, cups, baffles, *, turns=0, hazards=()):
    pieces = []
    for shape, x, y, width, offset in baffles:
        pieces.append(TOOLS.part(shape, x + offset, y, width, 1))
    board = TOOLS.board(identifier, size=size, sources=sources, cups=cups, baffles=pieces,
                        moves=28, turns=turns)
    board["parts"].extend(TOOLS.part("drain", *strip) for strip in hazards)
    return board


def build():
    a = [
        ACCEPTED["single-fork"],
        layout("canal-and-fork", 16, [6, 13], [(3, 11), (8, 12), (13, 10)],
               [("bar", 4, 7, 4, -3)]),
        ACCEPTED["cascade"],
        layout("double-branch", 20, [10], [(4, 16), (9, 13), (11, 16), (15, 15)],
               [("bar", 9, 5, 3, -1), ("bar", 5, 9, 4, 1), ("bar", 12, 9, 3, 1)]),
        layout("triple-descent", 24, [11], [(8, 17), (11, 19), (15, 20), (21, 20)],
               [("bar", 9, 5, 5, -2), ("bar", 12, 9, 5, 1), ("bar", 16, 13, 5, 2)]),
        layout("terrace-waterworks", 26, [11, 24], [(8, 20), (11, 22), (15, 21), (21, 22), (24, 16)],
               [("bar", 9, 5, 5, -4), ("bar", 12, 10, 5, 4), ("bar", 16, 15, 5, -4)],
               hazards=[(6, 18, 1, 3)]),
    ]
    b = [
        layout("spillway-mouth", 16, [8], [(3, 11), (11, 13)],
               [("bar", 4, 6, 7, 1)], hazards=[(13, 10, 1, 3)]),
        layout("protected-tributary", 18, [6, 14], [(2, 11), (9, 14), (14, 12)],
               [("bar", 3, 7, 6, 2)], hazards=[(11, 9, 2, 1)]),
        layout("parallel-forks", 20, [4, 14], [(1, 16), (7, 16), (11, 15), (17, 15)],
               [("bar", 2, 6, 5, 1), ("bar", 12, 9, 5, -2)]),
        layout("low-and-high-branches", 22, [5, 16], [(1, 18), (8, 18), (12, 19), (19, 18)],
               [("bar", 2, 12, 6, 2), ("bar", 13, 5, 6, -2)], hazards=[(9, 15, 2, 1)]),
        layout("pressure-valley", 22, [7, 17], [(3, 18), (9, 17), (13, 18), (19, 19)],
               [("bar", 4, 9, 5, -3), ("bar", 14, 6, 5, 2)], hazards=[(10, 15, 2, 1), (20, 14, 1, 3)]),
        layout("flood-barriers", 26, [5, 14, 23], [(1, 21), (8, 22), (11, 20), (17, 22), (23, 19)],
               [("bar", 2, 8, 6, 3), ("bar", 12, 11, 5, -3)],
               hazards=[(9, 19, 1, 3), (19, 18, 3, 1)]),
    ]
    c = [
        layout("ceiling-fork", 16, [7], [(3, 11), (10, 13)],
               [("bar", 4, 6, 6, 2)], turns=2),
        layout("sideways-river", 18, [6, 14], [(2, 13), (9, 15), (14, 11)],
               [("bar", 3, 8, 6, 3)], turns=3),
        ACCEPTED["opposed-headwaters"],
        layout("turned-cascade", 22, [10], [(5, 18), (12, 17), (19, 18)],
               [("bar", 6, 6, 7, 3), ("bar", 13, 11, 6, -3)], turns=2),
        layout("aperture-passage", 24, [5], [(5, 16), (11, 17), (16, 18)],
               [("outlet_bar", 9, 7, 5, -3), ("outlet_bar", 15, 11, 3, 4)], turns=3,
               hazards=[(7, 15, 3, 1), (18, 15, 1, 3)]),
        layout("crosswind-works", 25, [7, 22], [(2, 19), (9, 19), (16, 20), (22, 16)],
               [("bar", 3, 5, 7, 4), ("bar", 10, 11, 6, -4)], turns=1,
               hazards=[(18, 15, 3, 1)]),
    ]
    return {"sets": [{"id": key, "title": title, "levels": levels} for key, title, levels in (
        ("a", "Cascade Workshop", a), ("b", "Spillway Protection", b), ("c", "Rotated Headwaters", c),
    )]}


if __name__ == "__main__":
    write_json(HERE / "sets.json", build())
