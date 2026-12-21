"""Build the three original six-level centroid courses."""
from pathlib import Path

from pipeline_new.common import load_module, read_json, write_json


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "visual-courses" / "r11l"
FAMILY = {"p": "cyan", "a": "amber", "g": "green"}
CELL = tuple(range(8, 57, 12))


def court(art, name, rows, targets, budget):
    positions = {mark: [] for mark in (*FAMILY, ".")}
    anchors = []
    for y, row in enumerate(rows):
        for x, mark in enumerate(row):
            if mark == " ":
                continue
            point = [CELL[x], CELL[y]]
            anchors.append(point)
            positions[mark].append(point)
    groups = [{"key": key, "handles": positions[mark], "target": targets[mark]}
              for mark, key in FAMILY.items() if positions[mark]]
    return art.build_level({"id": name, "action_limit": budget, "snap": True,
                            "anchors": anchors, "groups": groups})


def main():
    art = load_module(PREVIOUS / "stage4/build_art.py")
    first, vacancy, relay = read_json(PREVIOUS / "stage5/course.json")["levels"]

    def level(name, rows, purple, amber, green=None, *, budget=13):
        targets = dict(p=purple, a=amber, g=green)
        return court(art, name, rows, targets, budget)

    sets = [
        {"id": "a", "title": "Open Courts", "levels": [
            level("open-left-posts", ["pp...", ".a.a.", " a.  "], [8, 14], [28, 24], budget=14),
            level("forked-ramp", ["p  . ", " .  a", " ap  ", " .  a"], [38, 20], [28, 28]),
            first,
            level("shoulder-switch", ["ppa  ", ". a .", "   .a"], [20, 14], [36, 20]),
            level("wide-spare", ["p    ", " .a. ", "a   p", " .a  "], [26, 20], [20, 32]),
            level("opposite-banks", ["p a .", "   p ", "a    ", "  .  ", "    a"], [20, 20], [40, 24]),
        ]},
        {"id": "b", "title": "Weighted Beams", "levels": [
            level("three-handle-weight", ["pp.  ", "p.   ", "a  a ", "   a "], [16, 12], [32, 36], budget=13),
            level("beam-tilt", ["p  .a", " .   ", "pa   ", "    .", "   p "], [36, 32], [32, 20]),
            level("paired-heavy-beams", [" ap  ", "   .a", "p  . ", "  p  ", "  a  "], [20, 28], [40, 28]),
            vacancy,
            level("unequal-heavy-beams", [".    ", "p a a", "   . ", "ap   ", "  p a"], [36, 28], [20, 32]),
            level("four-point-exchange", ["  p .", "p    ", "  a  ", " ap a", " p  a"], [26, 44], [38, 32]),
        ]},
        {"id": "c", "title": "Three-Circuit Relay", "levels": [
            level("green-holds", ["p a  ", ".  g ", " .g.a", "     ", "p    "], [8, 38], [50, 32], [38, 26]),
            level("relay-outside", ["   ap", "g   .", "  g  ", ".    ", "a  p "], [44, 32], [32, 38], [20, 26]),
            level("across-top-bank", ["g....", " p   ", "  a  ", "   .a", "  p g"], [26, 32], [56, 26], [44, 32]),
            level("zigzag-handoff", ["g .  ", "   pa", " a   ", "  .  ", "g   p"], [32, 32], [26, 20], [20, 50]),
            level("one-post-rotation", [" p   ", "a g  ", "  . p", "  a  ", "g    "], [20, 20], [32, 38], [14, 32]),
            relay,
        ]},
    ]
    write_json(HERE / "sets.json", {"sets": sets})


if __name__ == "__main__":
    main()
