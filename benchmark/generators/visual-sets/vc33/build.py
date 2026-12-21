"""Author three seven-level reservoir sets in the accepted VC33 map protocol."""
from pathlib import Path

from pipeline_new.common import ROOT, load_module, read_json, write_json


HERE = Path(__file__).resolve().parent
COURSE = ROOT / ".local" / "visual-courses" / "vc33"
HELPERS = load_module(COURSE / "author_contract.py", "vc33_set_helpers")
YELLOW, GREEN = 11, 14
SIZE, STEP = 32, 2


def canal(identifier, widths, lengths, axis, direction, tokens, marks, bridges=(), budget=34):
    lanes = []
    boundary = 0
    for width in widths:
        lanes.append(boundary + 2)
        boundary += 2 + width
    boundaries = [0] + [lane + width for lane, width in zip(lanes, widths)]
    anchor = SIZE if direction > 0 else 0
    rotation = (0 if axis == 1 else 90) + (0 if direction > 0 else 180)

    def xy(axial, cross):
        return (cross, axial) if axis == 1 else (axial, cross)

    columns = [HELPERS.column(lane, width, anchor, length, 24, loaded_capacity=22)
               for lane, width, length in zip(lanes, widths, lengths)]
    walls = [HELPERS.wall(*xy(0, boundary), *(xy(SIZE, 2))) for boundary in boundaries]
    mounted_tokens = [HELPERS.token(color, carrier, widths[carrier] // 2 - 1, rotation)
                      for color, carrier in tokens]
    targets = [
        HELPERS.target(color, *xy(anchor - desired - 3 if direction > 0 else desired, boundaries[boundary]),
                       [index for index in (boundary - 1, boundary) if 0 <= index < len(lanes)],
                       rotation, layer=2)
        for color, boundary, desired in marks
    ]
    controls = []
    rail = SIZE - 2 if direction > 0 else 1
    for left in range(len(lanes) - 1):
        right = left + 1
        controls.append(HELPERS.transfer(*xy(rail, boundaries[right] - 2), right, left, rotation))
        controls.append(HELPERS.transfer(*xy(rail, lanes[right]), left, right, rotation))
    for left, length in bridges:
        at = anchor - length - 8 if direction > 0 else length
        controls.append(HELPERS.bridge(*xy(at, boundaries[left + 1]), left, left + 1, rotation))
    gravity = [0, 0]
    gravity[axis] = direction * STEP
    camera = dict(x=0, y=0, width=SIZE, height=SIZE, background=3, letter_box=4)
    return HELPERS.board(identifier, gravity, camera, columns, mounted_tokens, targets, controls, walls, budget)


def build():
    old = read_json(COURSE / "stage5" / "course.json")["levels"]

    def down(identifier, lengths, tokens, marks, bridges=()):
        widths = (12, 10) if len(lengths) == 2 else (7, 9, 8)
        return canal(identifier, widths, lengths, 1, 1, tokens, marks, bridges)

    def right(identifier, lengths, tokens, marks, bridges=()):
        widths = (10, 12) if len(lengths) == 2 else (8, 7, 9)
        return canal(identifier, widths, lengths, 0, 1, tokens, marks, bridges)

    def up(identifier, lengths, tokens, marks, bridges=()):
        widths = (9, 13) if len(lengths) == 2 else (9, 8, 7)
        return canal(identifier, widths, lengths, 1, -1, tokens, marks, bridges)

    a = [
        down("first-sluice", (4, 12), [(YELLOW, 0)], [(YELLOW, 0, 6)]),
        down("even-water", (4, 12), [(YELLOW, 0), (GREEN, 1)], [(YELLOW, 0, 8), (GREEN, 2, 8)]),
        down("borrowed-water", (4, 0, 12), [(YELLOW, 0)], [(YELLOW, 0, 8)]),
        old[0],
        down("empty-feeder", (2, 10, 16), [(YELLOW, 0), (GREEN, 1)], [(GREEN, 0, 10), (YELLOW, 2, 10)], [(0, 10)]),
        down("high-sluice", (4, 10, 14), [(YELLOW, 0), (GREEN, 1)], [(GREEN, 0, 10), (YELLOW, 2, 10)], [(0, 12)]),
        down("double-spillway", (4, 8, 16), [(YELLOW, 0), (GREEN, 2)], [(GREEN, 0, 8), (YELLOW, 3, 10)], [(0, 10), (1, 12)]),
    ]
    b = [
        right("first-lock", (12, 4), [(YELLOW, 1)], [(YELLOW, 2, 6)]),
        right("chain-lock", (12, 2, 2), [(YELLOW, 2)], [(YELLOW, 3, 6)]),
        right("one-way-crossing", (6, 14), [(YELLOW, 0), (GREEN, 1)], [(GREEN, 0, 8), (YELLOW, 2, 12)], [(0, 10)]),
        right("side-chamber", (14, 4, 10), [(YELLOW, 1), (GREEN, 2)], [(GREEN, 1, 6), (YELLOW, 3, 12)], [(1, 10)]),
        old[1],
        right("lengthwise-relay", (6, 6, 16), [(YELLOW, 0), (GREEN, 2)], [(GREEN, 0, 8), (YELLOW, 3, 10)], [(0, 10), (1, 12)]),
        right("lengthwise-exchange", (4, 8, 16), [(YELLOW, 0), (GREEN, 2)], [(GREEN, 0, 12), (YELLOW, 3, 10)], [(0, 10), (1, 14)]),
    ]
    c = [
        up("inverted-flow", (6, 14), [(GREEN, 0)], [(GREEN, 0, 8)]),
        up("odd-chamber", (3, 9), [(YELLOW, 0), (GREEN, 1)], [(YELLOW, 0, 7), (GREEN, 2, 5)]),
        up("headwater-chain", (12, 4, 2), [(YELLOW, 2)], [(YELLOW, 3, 10)]),
        up("reverse-gate", (6, 6, 16), [(YELLOW, 0), (GREEN, 1)], [(GREEN, 0, 12), (YELLOW, 2, 6)], [(0, 10)]),
        up("two-gate-raise", (2, 12, 14), [(YELLOW, 0), (GREEN, 1)], [(GREEN, 0, 2), (YELLOW, 3, 14)], [(0, 10), (1, 12)]),
        old[2],
        up("reverse-locks", (4, 6, 18), [(YELLOW, 0), (GREEN, 2)], [(GREEN, 0, 12), (YELLOW, 3, 10)], [(0, 8), (1, 14)]),
    ]
    return {"sets": [
        {"id": "a", "title": "Downstream Sluices", "levels": a},
        {"id": "b", "title": "Horizontal Locks", "levels": b},
        {"id": "c", "title": "Inverted Headwaters", "levels": c},
    ]}


if __name__ == "__main__":
    write_json(HERE / "sets.json", build())
