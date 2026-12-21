"""Author three SB26 course sets and retain each accepted pilot board once."""
from pathlib import Path

from pipeline_new.common import read_json, write_json


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1] / "visual-pilots" / "sb26"
COLORS = dict(zip("ABCDEFGH", (9, 14, 15, 11, 13, 10, 7, 6)))
ROUTINE_COLORS = (8, 12, 6, 10)


def card(symbol):
    if symbol == "_":
        return None
    if symbol.isdecimal():
        return ["call", ROUTINE_COLORS[int(symbol)]]
    return ["token", COLORS[symbol]]


def requested_output(rows, row_index=0):
    colors = []
    for symbol in rows[row_index]:
        if symbol.isdecimal():
            colors.extend(requested_output(rows, int(symbol)))
        else:
            colors.append(COLORS[symbol])
    return colors


def lesson(identifier, target, initial, supply, positions, rack, budget, objective):
    if not (len(positions) == len(target) == len(initial)):
        raise ValueError(identifier)
    if any(len(row) != len(start) for row, start in zip(target, initial)):
        raise ValueError(f"Routine lengths disagree for {identifier}")
    if any((wanted.isdecimal() or given.isdecimal()) and wanted != given
           for routine, actual in zip(target, initial)
           for wanted, given in zip(routine, actual)):
        raise ValueError(f"Routine calls are fixed for {identifier}")
    slots, programs = [], []
    for index, ((left, top), routine) in enumerate(zip(positions, initial)):
        first = len(slots)
        slots.extend([left + 6 * offset, top] for offset in range(len(routine)))
        programs.append({"color": ROUTINE_COLORS[index], "slots": list(range(first, len(slots)))})
    output = requested_output(target)
    reserves = [[rack + 8 * index, 56] for index in range(len(supply))]
    level = {
        "id": identifier, "slots": slots, "reserves": reserves, "programs": programs,
        "cards": [card(symbol) for routine in initial for symbol in routine] + [card(symbol) for symbol in supply],
        "expected": output, "reference_x": (65 - 7 * len(output)) // 2, "energy": budget,
    }
    return level, objective


def build():
    originals = {row["id"]: row for row in read_json(PILOT / "stage5/course.json")["levels"]}

    def old(identifier, objective):
        return originals[identifier], objective

    sets = [
        ("a", "Signal Assembly", [
            old("signal-pair", "Assemble the two colors shown in the output row."),
            lesson("a-echo-pair", ("AAB",), ("BA_",), "A", [(23, 23)], 29, 4,
                   "Use the same color twice while preserving the final contrast."),
            lesson("a-four-lamps", ("ABCD",), ("AD_B",), "C", [(19, 31)], 28, 4,
                   "Exchange the reversed pair and fill the gap between them."),
            lesson("a-feedline", ("ABCD",), ("BCA_",), "D", [(15, 25)], 33, 5,
                   "Repair a three-card cycle and install the supply card."),
            lesson("a-inset", ("A1C", "BD"), ("B1A", "_D"), "C", [(21, 18), (34, 34)], 17, 5,
                   "Place the middle two emissions inside an orange subroutine."),
            old("crossed-signals", "Reorder the program and its subroutine with only one supply position."),
            lesson("a-repeat-section", ("1A1C", "BD"), ("1D1A", "C_"), "B", [(15, 22), (34, 40)], 27, 6,
                   "A shared routine emits the same pair on both calls, surrounding one main color."),
            lesson("a-sandwich", ("A1B2", "CD", "EF"), ("C1A2", "E_", "FB"), "D",
                   [(17, 19), (6, 37), (41, 37)], 27, 7,
                   "Fill two separate routines and coordinate their interleaved main outputs."),
        ]),
        ("b", "Fault-Finding Desk", [
            lesson("b-live-wire", ("ABC",), ("ABC",), "_", [(22, 29)], 28, 2,
                   "Confirm that the run action checks the already connected signal."),
            lesson("b-reversed-pair", ("ABC",), ("BAC",), "_", [(23, 22)], 22, 3,
                   "Exchange two faulty placements without touching the valid output."),
            lesson("b-reject-spare", ("ABCD",), ("EBC_",), "AD", [(19, 26)], 24, 4,
                   "Identify the wrong first card and reject it back into the supply."),
            old("repair-the-routine", "Repair the earlier card as well as filling the two gaps."),
            lesson("b-duplicated-fault", ("ACBCD",), ("DBACB",), "C", [(15, 28)], 28, 5,
                   "Recover a duplicate color from the supply and preserve its two separated occurrences."),
            lesson("b-shadow-lane", ("A1D", "BC"), ("C1B", "_A"), "D", [(33, 20), (13, 36)], 30, 6,
                   "A misplaced card inside a subroutine feeds an apparently distant output."),
            lesson("b-remote-check", ("A12", "BC", "DE"), ("D12", "EA", "B_"), "C",
                   [(29, 27), (8, 16), (8, 39)], 29, 6,
                   "Repair two independent routines on the left while reading the execution order on the right."),
            lesson("b-module-crosscheck", ("12A1", "BC", "DE"), ("12C1", "DB", "_A"), "E",
                   [(28, 18), (10, 34), (36, 39)], 31, 6,
                   "The first routine contributes twice. Restore both occurrences through one repair path."),
        ]),
        ("c", "Relay Dispatch", [
            lesson("c-relay-check", ("1", "AB"), ("1", "A_"), "B", [(35, 26), (14, 26)], 31, 3,
                   "Match a hollow call to its routine and place the missing downstream output."),
            lesson("c-two-entry-points", ("1A1", "BC"), ("1_1", "AC"), "B", [(25, 20), (19, 38)], 25, 4,
                   "A shared call runs on both sides of the main output."),
            lesson("c-left-then-right", ("12", "AB", "CD"), ("12", "A_","BD"), "C",
                   [(25, 18), (12, 36), (37, 36)], 28, 4,
                   "Read two sibling routine calls from left to right and put each signal into its own frame."),
            lesson("c-fork-rejoin", ("1A2", "BC", "D"), ("1C2", "DB", "_"), "A",
                   [(24, 28), (7, 13), (49, 42)], 28, 5,
                   "Follow the two branches through their enclosing frames and rejoin around a main color."),
            lesson("c-nested-relay", ("1A", "B2", "CD"), ("1D", "A2", "B_"), "C",
                   [(35, 17), (20, 30), (8, 43)], 28, 6,
                   "The first child calls a second child before the main routine emits its last color."),
            lesson("c-return-loop", ("1A1", "B2", "CD"), ("1B1", "_2", "DA"), "C",
                   [(12, 19), (29, 30), (44, 42)], 28, 6,
                   "The shared child expands a nested child on each of its two finite calls."),
            lesson("c-shared-branch", ("12", "A3", "3B", "CD"), ("12", "_3", "3C", "DA"), "B",
                   [(24, 17), (10, 31), (38, 31), (24, 45)], 28, 6,
                   "Both main branches call the same inner routine, with its output appearing in different contexts."),
            lesson("c-three-hop-return", ("1A2", "3B", "C3", "DE"), ("1D2", "3E", "A3", "B_"), "C",
                   [(21, 13), (7, 28), (43, 29), (25, 43)], 26, 7,
                   "Follow both nested paths and repair the shared inner routine without exceeding the energy budget."),
        ]),
    ]
    courses, notes = [], []
    for key, title, entries in sets:
        courses.append({"id": key, "title": title, "levels": [level for level, _ in entries]})
        notes.append({"id": key, "title": title,
                      "levels": [{"id": level["id"], "objective": objective} for level, objective in entries]})
    write_json(ROOT / "sets.json", {"sets": courses})
    write_json(ROOT / "design.json", {"sets": notes})


if __name__ == "__main__":
    build()
