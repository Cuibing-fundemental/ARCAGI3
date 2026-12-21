"""Author the three original socket maps in their teaching order."""


PRIMARY = 8
SECONDARY = 13
SHELL = {" ": -1, "#": 0, "m": 3, "a": PRIMARY, "b": SECONDARY}


def piece(rows, color, x, y, turns=0):
    palette = {**SHELL, "+": color}
    return {"position": [x, y], "turns": turns,
            "pixels": [[palette[glyph] for glyph in row] for row in rows]}


def board(name, width, height, background, budget, selected, pieces):
    return {"id": name, "width": width, "height": height, "background": background,
            "masked": False, "budget": budget, "selected": selected, "pieces": pieces}


def build():
    # Every row uses the same footprint width. Each shape gets a contrasting
    # shell color and an outline position that points towards each port.
    left = (" ++ a", "+++m ", "++++b", " ++  ")
    right = ("a+++", " m++", "b+++", " ++ ")
    middle = ("a+++", " m++", "+++b", " ++ ")
    bridge = ("b++b", "m  m", "++++", " ++ ")

    levels = [
        board("first-contact", 12, 9, 10, 14, 0, [
            piece(left, 12, 0, 3),
            piece(right, 14, 6, 3),
        ]),
        board("quarter-turn", 12, 10, 2, 16, 1, [
            piece(left, 9, 2, 2),
            piece(right, 15, 8, 3, 3),
        ]),
        board("three-way-lock", 12, 10, 10, 17, 0, [
            piece(left, 12, 0, 3),
            piece(middle, 15, 5, 3),
            piece(bridge, 14, 3, 6, 3),
        ]),
    ]
    return {"title": "CN04 Visual Course - Socket Workshop", "levels": levels,
            "required_rules": [["translation", "pairing"], ["translation", "rotation", "pairing"],
                               ["selection", "translation", "rotation", "pairing"]]}
