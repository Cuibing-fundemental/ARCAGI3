"""Author three six-room color-stencil courses."""
from pathlib import Path
import sys

from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "visual-pilots" / "ft09"
sys.path.insert(0, str(PILOT))
from author_contract import board, cell  # noqa: E402
from build_course import workspace, stencil  # noqa: E402


BLUE, RED, ORANGE = 9, 8, 12
TWO = (BLUE, RED)
THREE = (BLUE, RED, ORANGE)
RED_CLUE = {(0, 0): RED}
RING = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def room(identifier, clues, targets, *, palette=TWO, links=None, start=None, origin=(14, 13)):
    """Map stencil coordinates to the native four-pixel pitch."""
    links = links or {}
    start = start or {}

    def point(coordinate):
        return tuple(base + value * 4 for base, value in zip(origin, coordinate, strict=True))

    pixel_goals = {point(position): ink for position, ink in targets.items()}
    return board(identifier, [cell(point(position), start.get(position, BLUE), links.get(position, ()))
                              for position in targets],
                 [stencil(point(position), ink, pixel_goals) for position, ink in clues.items()],
                 palette=palette, panels=workspace(palette), budget=18)


def monochrome(identifier, positions, **options):
    return room(identifier, RED_CLUE, dict.fromkeys(positions, RED), **options)


def combine(identifier, rows_offset, left, shared, right, *, links=None, palette=THREE):
    """Pair stencil centers two pitches apart with an explicit shared column."""
    goals = dict(zip(((-1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)), left, strict=True))
    goals.update(zip(((1, -1), (1, 0), (1, 1)), shared, strict=True))
    goals.update(zip(((2, -1), (3, -1), (3, 0), (2, 1), (3, 1)), right, strict=True))
    return room(identifier, {(0, 0): RED, (2, 0): ORANGE}, {pt: ink for pt, ink in goals.items() if ink is not None},
                palette=palette, links=links, origin=(10, rows_offset))


def build():
    older = {level["id"]: level for level in read_json(PILOT / "stage5/course.json")["levels"]}
    a = [
        monochrome("first-print", [(0, -1)]),
        room("near-and-far", RED_CLUE, {(-1, -1): BLUE, (0, -1): RED, (1, 0): RED}),
        older["ink-compass"],
        room("keep-the-corners", RED_CLUE, {point: (BLUE if all(point) else RED) for point in RING}),
        monochrome("upper-aperture", [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 1)]),
        room("offset-bands", {(-1, 0): RED, (1, 0): RED},
             {(-2, -1): RED, (-1, -1): RED, (0, -1): BLUE, (0, 0): RED, (0, 1): BLUE,
              (1, 1): RED, (2, 1): RED, (2, 0): RED}),
    ]
    b = [
        monochrome("double-mark", [(0, -1), (1, -1)], links={(0, -1): ((1, 0),)}),
        room("leave-the-border", RED_CLUE, {(-1, -1): RED, (0, -1): RED, (1, -1): RED, (1, 0): BLUE},
             links={(-1, -1): ((1, 0),), (1, -1): ((0, 1),)}),
        room("broken-fan", RED_CLUE, {(-1, -1): RED, (0, -1): RED, (-1, 0): RED, (1, 0): RED, (1, 1): BLUE},
             links={(-1, -1): ((0, 1),), (1, 0): ((0, 1),)}),
        room("switching-corner", RED_CLUE, dict.fromkeys(RING, RED),
             links={(0, -1): ((-1, 0), (1, 0)), (1, 0): ((-1, 1),)}),
        older["magenta-fan"],
        room("coupled-columns", {(-1, 0): RED, (1, 0): BLUE},
             {(-2, -1): RED, (-1, -1): RED, (0, -1): RED, (0, 0): BLUE, (0, 1): RED,
              (-2, 0): RED, (-2, 1): RED, (-1, 1): RED, (1, -1): RED,
              (2, -1): BLUE, (2, 0): RED, (1, 1): RED, (2, 1): RED},
             links={(-1, -1): ((1, 0),), (1, 1): ((-1, 0), (1, 0)), (-2, 1): ((0, -1),)}),
    ]
    c = [
        room("third-color", {(0, 0): ORANGE}, {(0, -1): ORANGE, (1, 0): BLUE}, palette=THREE),
        room("warm-and-cool", {(-1, 0): RED, (1, 0): ORANGE},
             {(-2, 0): RED, (0, 0): BLUE, (2, 0): ORANGE, (0, 1): BLUE}, palette=THREE),
        room("orange-wing", {(-1, 0): RED, (1, 0): ORANGE},
             {(-2, -1): RED, (-1, -1): RED, (-2, 1): RED, (-1, 1): RED, (0, 0): BLUE,
              (2, 0): ORANGE, (2, 1): ORANGE},
             palette=THREE, links={(-2, -1): ((1, 0),), (2, 0): ((0, 1),)}),
        combine("central-seam", 14, (RED, None, None, None, None), (RED, BLUE, ORANGE),
                (ORANGE, None, None, ORANGE, None), links={(2, -1): ((-1, 1),), (1, 1): ((1, 0),)}),
        older["overlapping-stencils"],
        combine("braided-inks", 15, (RED, RED, None, RED, RED), (BLUE, RED, ORANGE),
                (ORANGE, ORANGE, None, ORANGE, ORANGE),
                links={(0, -1): ((-1, 0),), (2, -1): ((1, 0),), (0, 1): ((-1, 0),),
                       (2, 1): ((1, 0),)}),
    ]
    sets = [dict(id=key, title=title, levels=levels) for key, title, levels in (
        ("a", "Compass Prints", a), ("b", "Linked Ink Workshop", b), ("c", "Three-Color Weave", c))]
    write_json(HERE / "sets.json", {"sets": sets})


if __name__ == "__main__":
    build()
