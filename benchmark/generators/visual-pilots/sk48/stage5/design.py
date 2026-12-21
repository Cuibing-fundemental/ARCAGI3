"""Design three new workshops with progressively coupled rail constraints."""
from stage2.author import board, rail


def course():
    first = board(
        "amber-reach", (15, 15, 24, 26),
        [rail((9, 27), 0, 1, [11], (24, 56))],
        [(27, 27, 11)], limit=9,
    )
    second = board(
        "switchback-sort", (17, 12, 30, 31),
        [rail((11, 30), 0, 1, [8, 14], (22, 56))],
        [(29, 24, 8), (35, 24, 14), (29, 18, 9)],
        tracks=[(13, 26, 2, 8), (13, 20, 2, 8)], limit=12,
    )
    third = board(
        "crossing-orders", (17, 8, 39, 36),
        [rail((11, 32), 0, 3, [8, 14], (8, 56)),
         rail((50, 8), 90, 1, [11], (42, 56), "fixture_alt_head")],
        [(29, 26, 8), (35, 26, 14), (50, 20, 11), (29, 20, 9)],
        tracks=[(13, 28, 2, 8), (13, 22, 2, 8)],
        stops=[(47, 26), (50, 32)], limit=10,
    )
    return {"title": "Rail Orders", "levels": [first, second, third]}
