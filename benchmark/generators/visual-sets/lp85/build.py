"""Build three original LP85 courses with paths, switches, and exchange junctions."""
from collections import deque
from pathlib import Path
import sys

from pipeline_new.common import read_json, write_json


HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "visual-pilots" / "lp85"
sys.path.insert(0, str(PILOT))
from verify_course import board


def loop(corners):
    points = []
    for start, stop in zip(corners, corners[1:] + corners[:1]):
        x, y = start
        dx = 3 * ((stop[0] > x) - (stop[0] < x))
        dy = 3 * ((stop[1] > y) - (stop[1] < y))
        if (dx == 0) == (dy == 0):
            raise ValueError(f"Unaligned path segment {start} to {stop}")
        while (x, y) != stop:
            points.append((x, y))
            x, y = x + dx, y + dy
    if len(points) != len(set(points)):
        raise ValueError("A single route must not visit a coordinate twice.")
    return points


def rectangle(left, top, right, bottom):
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def distances(start, paths, excluded=None):
    moves = []
    for index, path in enumerate(paths):
        if index != excluded:
            forward = dict(zip(path, path[1:] + path[:1]))
            moves.extend((forward, {target: source for source, target in forward.items()}))
    result = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for move in moves:
            outcome = tuple(move.get(token, token) for token in current)
            if outcome not in result:
                result[outcome] = result[current] + 1
                queue.append(outcome)
    return result


def token_placement(paths, depth, tokens, crossing):
    endpoint = paths[1] if len(paths) > 1 else paths[0]
    first = [cell for cell in paths[0] if len(paths) == 1 or cell not in endpoint]
    last = [cell for cell in endpoint if len(paths) == 1 or cell not in paths[0]]
    first_indices = (0, 1, len(first) // 3, len(first) // 2, len(first) - 2)
    last_indices = (len(last) // 2, len(last) // 3, len(last) - 1, 0, 2)
    pairs = list(zip(first_indices, last_indices))
    pairs.extend((left, right) for left in first_indices for right in last_indices if (left, right) not in pairs)
    for left, right in pairs:
        start = (first[left], last[right]) if tokens == 2 else (first[left],)
        if len(set(start)) != len(start):
            continue
        nearby = distances(start, paths)
        alternatives = [distances(start, paths, index) for index in range(len(paths))]
        candidates = [
            pair for pair, steps in nearby.items()
            if steps == depth and all(search.get(pair, depth + 1) > depth for search in alternatives)
            and all(source != dest for source, dest in zip(start, pair))
            and (not crossing or (pair[0] in last and pair[-1] in first))
            and (len(pair) == 1 or sum(abs(a - b) for a, b in zip(*pair)) >= 5)
        ]
        if candidates:
            candidates.sort(key=lambda pair: (
                sum(sum(abs(a - b) for a, b in zip(src, dst)) for src, dst in zip(start, pair)),
                pair,
            ))
            return start, candidates[-1]
    raise ValueError(f"No readable target placement at depth {depth} for {len(paths)} tracks.")


def stage(identifier, corners, depth, page, *, tokens=2, crossing=False):
    paths = [loop(path) for path in corners]
    start, goals = token_placement(paths, depth, tokens, crossing)
    colors = (11, 12)
    switches = [((1, 0), (5, 0)), ((13, 0), (17, 0)), ((24, 25), (29, 25))]
    level = board(identifier, paths, switches[:len(paths)], list(zip(goals, colors)),
                  dict(zip(start, colors)), depth + 5, page, (32, 30))
    level["style"]["page_count"] = 8
    return level


def ellipse_sequences():
    r = rectangle
    crooked = [(5, 5), (26, 5), (26, 17), (20, 17), (20, 23), (8, 23), (8, 17), (5, 17)]
    return [
        ([crooked], 4),
        ([r(2, 5, 11, 17), r(17, 8, 26, 23)], 6),
        ([r(5, 5, 14, 23), r(20, 5, 29, 17)], 8),
        ([r(2, 5, 17, 20), r(14, 8, 29, 23)], 10),
        ([r(2, 8, 20, 23), r(14, 5, 29, 17)], 12),
        ([r(2, 5, 14, 17), r(17, 11, 29, 23), r(8, 8, 23, 20)], 14),
        ([r(2, 5, 11, 20), r(20, 8, 29, 23), r(8, 11, 23, 17)], 16),
    ]


def canal_sequences():
    r = rectangle
    inset = [(5, 5), (20, 5), (20, 11), (26, 11), (26, 23), (8, 23), (8, 14), (5, 14)]
    bridge = [(2, 5), (29, 5), (29, 11), (20, 11), (20, 14), (2, 14)]
    return [
        ([inset], 3),
        ([bridge], 5),
        ([r(5, 5, 23, 11), r(8, 17, 26, 23)], 6),
        ([r(2, 5, 23, 14), r(8, 11, 29, 23)], 9),
        ([r(5, 5, 26, 17), r(2, 14, 23, 23)], 11),
        ([r(2, 5, 17, 11), r(11, 17, 29, 23), r(8, 8, 23, 20)], 13),
        ([r(2, 5, 20, 14), r(8, 17, 29, 23), r(5, 11, 26, 20)], 15),
    ]


def switchyard_sequences():
    r = rectangle
    steps = [(2, 8), (14, 8), (14, 5), (26, 5), (26, 20), (20, 20), (20, 23), (2, 23)]
    elbow = [(2, 5), (26, 5), (26, 11), (11, 11), (11, 23), (2, 23)]
    offset = [(8, 8), (23, 8), (23, 17), (29, 17), (29, 23), (8, 23)]
    return [
        ([steps], 3),
        ([elbow], 5),
        ([r(2, 5, 8, 23), r(14, 8, 26, 20)], 6),
        ([elbow, r(14, 14, 29, 23)], 8),
        ([r(2, 5, 17, 20), offset], 10),
        ([r(2, 5, 17, 17), r(11, 11, 29, 23)], 12),
        ([r(2, 5, 11, 23), r(17, 5, 29, 14), r(8, 11, 23, 20)], 16),
    ]


def main():
    previous = read_json(PILOT / "stage5/course.json")["levels"]
    plans = [
        ("a", "Elliptic Transfer", ellipse_sequences(), 0),
        ("b", "Canal Crossing", canal_sequences(), 3),
        ("c", "Switchyard Exchange", switchyard_sequences(), 6),
    ]
    output = []
    for index, (key, title, tasks, preserve_at) in enumerate(plans):
        levels = []
        for number, (paths, depth) in enumerate(tasks, 1):
            number += len(levels) >= preserve_at
            if len(levels) == preserve_at:
                levels.append(previous[index])
            identifier = f"{key}-{number}-{title.lower().replace(' ', '-')}"
            try:
                levels.append(stage(identifier, paths, depth, number,
                                    tokens=1 if number <= 2 else 2, crossing=number >= 5))
            except ValueError as exc:
                raise ValueError(f"{identifier}: {exc}") from exc
        output.append({"id": key, "title": title, "levels": levels})
    write_json(HERE / "sets.json", {"sets": output})


if __name__ == "__main__":
    main()
