"""Write increasing-difficulty levels using CD82's existing press-room map format."""
from copy import deepcopy


GAME_ID = "cd82"
TITLE = "CD82 · Folded Prints"
REQUIRED = {"move_station", "select_ink", "stamp_panel", "fine_stencil", "match_pattern"}
WHITE, BLUE, PURPLE = 0, 9, 15


def bent_ribbon(x, y):
    if x >= 7 and 3 <= y < 7:
        return PURPLE
    if y <= x:
        return BLUE
    return PURPLE if y < 5 else WHITE


def lower_ribbon(x, y):
    if y >= 7 and 3 <= x < 7:
        return PURPLE
    if x + y >= 9:
        return BLUE
    return PURPLE if x >= 5 else WHITE


def author(base):
    levels = [base]
    specifications = [
        ("side-fold", 7, bent_ribbon, "The third mark is now a right-edge tab. Find the path from the northwest tool through the north and northeast stations to the east stamp."),
        ("return-fold", 0, lower_ribbon, "Start from the north and work around the eastern half of the ring. Use a right-side foundation and a southeast overprint, then restore the bottom tab."),
    ]
    notes = [{"id": base["id"], "design": "The unchanged Folded Ribbon pilot introduces the overlapping top print, diagonal and fine tool."}]
    for identifier, station, pattern, explanation in specifications:
        trial = deepcopy(base)
        trial.update(id=identifier, initial_station=station,
                     target=[pattern(x, y) for y in range(10) for x in range(10)])
        levels.append(trial)
        notes.append({"id": identifier, "design": explanation})
    return levels, notes, [REQUIRED] * len(levels)
