"""Author three SK48 workshops with ordered, structurally distinct challenges."""
from pathlib import Path
import sys

from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "visual-pilots" / "sk48"
sys.path.insert(0, str(PILOT))

from stage2.author import board, rail


def point(col, row):
    return 9 + 6 * col, 7 + 6 * row


def nozzle(col, row, heading, length, target, alternate=False):
    head = "fixture_alt_head" if alternate else "fixture_head"
    return rail(point(col, row), heading, length, target, (34 if alternate else 7, 56), head)


def workshop(identifier, rails, tokens, *, vertical=(), horizontal=(), stops=(), limit=12,
             bounds=(1, 1, 6, 6)):
    left, top, right, bottom = bounds
    x, y = point(left, top)
    extent = (x, y, (right - left + 1) * 6, (bottom - top + 1) * 6)
    tracks = []
    for col, row in vertical:
        gx, gy = point(col, row)
        tracks.append((gx + 2, gy + 2, 2, 8))
    for col, row in horizontal:
        gx, gy = point(col, row)
        tracks.append((gx + 2, gy + 2, 8, 2))
    return board(identifier, extent, rails,
                 [(*point(col, row), palette) for col, row, palette in tokens],
                 tracks=tracks, stops=[point(*cell) for cell in stops], limit=limit, undo=False)


def capture_workshop(accepted):
    """Lead with markers and progressively combine color order, lanes, and axes."""
    return [
        workshop("a-pair-rivet", [nozzle(0, 2, 0, 1, [8, 14])],
                 [(2, 2, 8), (3, 2, 14)], stops=[(4, 2)], limit=7),
        accepted,
        workshop("a-drop-well", [nozzle(3, 0, 90, 2, [14, 9])],
                 [(3, 3, 14), (3, 4, 9), (5, 3, 11)], stops=[(3, 6)], limit=8),
        workshop("a-three-band", [nozzle(0, 4, 0, 2, [8, 14, 11])],
                 [(2, 2, 8), (3, 2, 14), (4, 2, 11), (4, 3, 9)],
                 vertical=[(0, 2), (0, 3)], stops=[(6, 2)], limit=9),
        workshop("a-paired-gates",
                 [nozzle(0, 2, 0, 1, [8, 11]), nozzle(7, 5, 180, 1, [14], True)],
                 [(2, 2, 8), (3, 2, 11), (5, 5, 14)],
                 stops=[(4, 2), (3, 5)], limit=10),
        workshop("a-low-transfer",
                 [nozzle(0, 4, 0, 1, [8, 14]), nozzle(6, 0, 90, 2, [9], True)],
                 [(2, 3, 8), (3, 3, 14), (6, 3, 9), (3, 4, 11)],
                 vertical=[(0, 3)], stops=[(5, 3), (6, 5)], limit=11),
        workshop("a-counterflow",
                 [nozzle(0, 3, 0, 1, [11, 8]), nozzle(7, 5, 180, 1, [14, 9], True)],
                 [(2, 3, 11), (3, 3, 8), (5, 4, 14), (4, 4, 9), (5, 5, 11)],
                 vertical=[(7, 4)], stops=[(5, 3), (2, 4)], limit=12),
        workshop("a-split-freight",
                 [nozzle(0, 5, 0, 2, [8, 14, 11]), nozzle(6, 0, 90, 1, [9, 14], True)],
                 [(2, 4, 8), (3, 4, 14), (4, 4, 11), (6, 2, 9), (6, 3, 14), (3, 5, 9)],
                 vertical=[(0, 4)], stops=[(5, 4)], limit=14),
    ]


def siding_workshop(accepted):
    """Combine contraction, lateral moves, and stop-limited color capture."""
    return [
        workshop("b-short-siding", [nozzle(0, 4, 0, 3, [11])],
                 [(2, 3, 11)], vertical=[(0, 3)], stops=[(3, 3)], limit=6),
        workshop("b-overhang", [nozzle(0, 4, 0, 4, [14])],
                 [(2, 3, 14), (3, 4, 8)], vertical=[(0, 3)], stops=[(3, 3)], limit=7),
        workshop("b-sideways-shaft", [nozzle(4, 0, 90, 4, [9])],
                 [(2, 2, 9), (4, 3, 11)], horizontal=[(2, 0), (3, 0)],
                 stops=[(2, 3), (3, 3)], limit=8),
        accepted,
        workshop("b-long-siding", [nozzle(0, 5, 0, 5, [8])],
                 [(2, 2, 8), (4, 3, 9)], vertical=[(0, 2), (0, 3), (0, 4)],
                 stops=[(3, 2), (3, 4)], limit=10),
        workshop("b-switch-plates",
                 [nozzle(0, 4, 0, 4, [11]), nozzle(7, 5, 180, 3, [14], True)],
                 [(2, 3, 11), (5, 6, 14)], vertical=[(0, 3), (7, 5)],
                 stops=[(3, 3), (4, 6)], limit=11),
        workshop("b-late-transfer",
                 [nozzle(0, 5, 0, 5, [8]), nozzle(6, 0, 90, 3, [9], True)],
                 [(2, 2, 8), (5, 2, 9), (3, 4, 14)], vertical=[(0, 2), (0, 3), (0, 4)],
                 horizontal=[(5, 0)], stops=[(3, 2), (3, 4), (5, 3)], limit=13),
        workshop("b-siding-dispatch",
                 [nozzle(0, 5, 0, 5, [8]), nozzle(6, 0, 90, 4, [9], True)],
                 [(2, 2, 8), (4, 2, 9), (5, 5, 11), (3, 4, 14)],
                 vertical=[(0, 2), (0, 3), (0, 4)], horizontal=[(4, 0), (5, 0)],
                 stops=[(3, 2), (3, 4), (4, 3), (5, 3)], limit=15),
    ]


def dispatch_workshop(accepted):
    """Develop click selection and progressively coordinate different rail axes."""
    return [
        workshop("c-two-keys",
                 [nozzle(0, 3, 0, 1, [11]), nozzle(5, 0, 90, 1, [9], True)],
                 [(1, 3, 11), (5, 1, 9)], stops=[(2, 3), (5, 2)], limit=7),
        workshop("c-staggered-load",
                 [nozzle(0, 2, 0, 1, [8, 14]), nozzle(5, 0, 90, 1, [11], True)],
                 [(2, 2, 8), (3, 2, 14), (5, 1, 11)], stops=[(4, 2), (5, 2)], limit=8),
        workshop("c-bent-gutter",
                 [nozzle(0, 4, 0, 1, [8, 11]), nozzle(6, 0, 90, 1, [14], True)],
                 [(2, 3, 8), (3, 3, 11), (6, 2, 14), (3, 4, 9)],
                 vertical=[(0, 3)], stops=[(4, 3), (6, 3)], limit=9),
        workshop("c-outer-corral",
                 [nozzle(0, 4, 0, 1, [8, 11]), nozzle(5, 0, 90, 1, [14], True)],
                 [(2, 3, 8), (3, 3, 11), (5, 2, 14), (3, 4, 9)],
                 vertical=[(0, 3)], stops=[(4, 3), (5, 4)], limit=10),
        accepted,
        workshop("c-crossing-buffer",
                 [nozzle(0, 3, 0, 2, [8, 14]), nozzle(3, 0, 90, 6, [9], True)],
                 [(4, 3, 8), (5, 3, 14), (3, 1, 9)], stops=[(6, 3)], limit=13),
        workshop("c-sliding-cross",
                 [nozzle(0, 4, 0, 2, [8, 14]), nozzle(4, 0, 90, 4, [11], True)],
                 [(4, 3, 8), (5, 3, 14), (5, 1, 11), (2, 4, 9)],
                 vertical=[(0, 3)], horizontal=[(4, 0)], stops=[(6, 3), (5, 2)], limit=14),
        workshop("c-double-interlock",
                 [nozzle(0, 5, 0, 2, [8, 14]), nozzle(3, 0, 90, 6, [11], True)],
                 [(4, 4, 8), (5, 4, 14), (4, 2, 11), (3, 5, 9)],
                 vertical=[(0, 4)], horizontal=[(3, 0)], stops=[(6, 4), (4, 3)], limit=16),
    ]


def main():
    accepted = read_json(PILOT / "stage5/course.json")["levels"]
    sets = [
        {"id": "a", "title": "Rail Orders A: Capture Workshop", "levels": capture_workshop(accepted[0])},
        {"id": "b", "title": "Rail Orders B: Siding Workshop", "levels": siding_workshop(accepted[1])},
        {"id": "c", "title": "Rail Orders C: Dispatcher Workshop", "levels": dispatch_workshop(accepted[2])},
    ]
    write_json(HERE / "sets.json", {"sets": sets})


if __name__ == "__main__":
    main()
