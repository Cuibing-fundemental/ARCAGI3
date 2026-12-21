"""Author three original rooms using the verified stencil and tile primitives."""
from author_contract import NEIGHBORS, board, cell, clue


BLUE, RED, ORANGE = 9, 8, 12


def panel(at, pixels, layer=-1):
    return {"at": list(at), "pixels": pixels, "layer": layer}


def workspace(palette):
    surface = [[5] * 28 for _ in range(21)]
    surface[0] = [2] * 28
    surface[-1] = [2] * 28
    for row in surface[1:-1]:
        row[0] = row[-1] = 3
    # The left-to-right swatches expose the rotation order. Small arrows
    # are deliberately placed outside the interactive tile grid.
    swatches = []
    for index, color in enumerate(palette):
        swatches.append(panel((4 + 8 * index, 1), [[color] * 3 for _ in range(3)]))
        if index + 1 < len(palette):
            arrow = [[-1, -1, 1, -1], [1, 1, 1, 1], [-1, -1, 1, -1]]
            swatches.append(panel((8 + 8 * index, 1), arrow))
    return [panel((2, 6), surface), *swatches]


def stencil(point, ink, desired):
    x, y = point
    colors = [desired.get((x + 4 * dx, y + 4 * dy)) for dx, dy in NEIGHBORS]
    return clue(point, ink, [color == ink for color in colors], [3 if color is None else 2 for color in colors])


def original_levels():
    palette = (BLUE, RED)
    intro_center = (15, 15)
    intro_targets = {(15, 11): RED, (11, 15): RED, (19, 15): RED, (15, 19): BLUE}
    intro = board("ink-compass", [cell(point) for point in intro_targets],
                  [stencil(intro_center, RED, intro_targets)], palette=palette,
                  panels=workspace(palette), budget=8)

    relay_center = (15, 15)
    relay_targets = {(15 + 4 * dx, 15 + 4 * dy): RED for dx, dy in NEIGHBORS}
    relay_targets[(19, 15)] = BLUE
    fan = {(11, 11): ((1, 0), (0, 1)), (19, 19): ((0, -1),)}
    relay = board("magenta-fan", [cell(point, links=fan.get(point, ())) for point in relay_targets],
                  [stencil(relay_center, RED, relay_targets)], palette=palette,
                  panels=workspace(palette), budget=12)

    palette = (BLUE, RED, ORANGE)
    overlap_targets = {
        (7, 9): RED, (11, 9): RED, (15, 9): RED, (19, 9): ORANGE, (23, 13): ORANGE,
        (15, 13): BLUE, (11, 17): RED, (15, 17): ORANGE, (19, 17): ORANGE,
    }
    couplings = {(11, 9): ((1, 0),), (15, 17): ((-1, 0), (1, 0)), (19, 9): ((1, 1),)}
    overlap = board("overlapping-stencils",
                    [cell(point, links=couplings.get(point, ())) for point in overlap_targets],
                    [stencil((11, 13), RED, overlap_targets), stencil((19, 13), ORANGE, overlap_targets)],
                    palette=palette, panels=workspace(palette), budget=16)
    lessons = [
        {"id": intro["id"], "title": "Ink Compass",
         "objective": "Learn that a white stencil mark requires its neighbor to match the center ink.",
         "required_rules": ["cycle-ink", "match-stencils"]},
        {"id": relay["id"], "title": "Magenta Fan",
         "objective": "Use directional magenta marks to rotate extra neighbors while leaving one tile blue.",
         "required_rules": ["cycle-ink", "cycle-linked", "match-stencils"]},
        {"id": overlap["id"], "title": "Overlapping Stencils",
         "objective": "Coordinate two stencils across the shared column of neighbors using a three-color cycle.",
         "required_rules": ["cycle-ink", "cycle-linked", "match-stencils"]},
    ]
    return [intro, relay, overlap], lessons
