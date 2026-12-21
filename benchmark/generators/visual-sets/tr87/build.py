"""Author three TR87 sequences around distinct translation skills."""
from pathlib import Path

from pipeline_new.common import ROOT, load_module, read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = ROOT / ".local/visual-courses/tr87"
TOOLS = load_module(PILOT / "run_tr87.py")
ACCEPTED = {level["id"]: level for level in read_json(PILOT / "stage5/course.json")["levels"]}


def sheet(identifier, pairs, source, target, *, chain=0, mode="target"):
    rules = [[list(left), list(right)] for left, right in pairs]
    return TOOLS.sheet(identifier, rules, list(source), list(target), chain=chain, mode=mode, decoration=True)


def build():
    a = [
        sheet("neighbor-symbols", [([0], [2]), ([1], [4])], [0, 1], [0, 0]),
        sheet("short-and-wide", [([0, 1], [3]), ([2], [4, 0])], [0, 1, 2], [0, 0, 2]),
        sheet("first-prefix-wins", [([0, 1], [3, 4]), ([0], [1]), ([1], [2]), ([2], [5, 6])],
              [0, 1, 2], [0, 0, 0, 0]),
        ACCEPTED["variable-length"],
        sheet("echo-before-tail", [([2], [3, 3]), ([0, 1], [4]), ([1], [5])],
              [2, 0, 1, 1], [0, 0, 0, 0]),
        sheet("divide-and-join", [([0, 1], [3, 4, 4]), ([2, 3], [1]),
                                  ([0], [6]), ([4], [1])], [0, 1, 2, 3, 4], [0, 0, 0, 0, 0]),
    ]
    b = [
        ACCEPTED["legacy-level-1"],
        sheet("shift-both-outputs", [([0], [0, 1]), ([1, 2], [2])],
              [0, 1, 2], [3, 4, 5], mode="rules"),
        sheet("find-the-new-inputs", [([6], [0]), ([3], [6])],
              [0, 2], [3, 4], mode="rules"),
        sheet("four-moving-sides", [([6], [0, 1]), ([2, 3], [6])],
              [0, 1, 2], [3, 4, 3], mode="rules"),
        sheet("repair-the-longest-side", [([5], [1, 3]), ([3, 4], [1])],
              [0, 1, 2], [3, 5, 3], mode="rules"),
        sheet("bind-two-tables", [([5, 1], [0, 0]), ([3], [0, 1])],
              [1, 4], [3, 4, 3, 4], chain=1, mode="rules"),
    ]
    c = [
        sheet("two-stage-practice", [([0], [0, 1]), ([0], [2]), ([1], [3])],
              [0], [0, 0], chain=1),
        sheet("second-table-expansion", [([0], [0, 1]), ([0], [2, 4]), ([1], [5])],
              [0], [0, 0, 0], chain=1),
        sheet("pair-through-relay", [([0, 2], [0, 1, 0]), ([0], [3]), ([1], [4])],
              [0, 2], [0, 0, 0], chain=1),
        sheet("repeat-the-relay", [([2], [0, 1]), ([0], [3]), ([1], [4])],
              [2, 2], [0, 0, 0, 3], chain=1),
        ACCEPTED["relay-alphabet"],
        sheet("missing-intermediate", [([0], [3]), ([0], [0, 1]), ([0], [3]), ([1], [4])],
              [0, 0], [0, 0, 0, 0], chain=2),
    ]
    return {"sets": [{"id": key, "title": title, "levels": levels} for key, title, levels in (
        ("a", "Prefix and Length", a), ("b", "Rule-Side Repairs", b), ("c", "Relay Translation", c),
    )]}


if __name__ == "__main__":
    write_json(HERE / "sets.json", build())
