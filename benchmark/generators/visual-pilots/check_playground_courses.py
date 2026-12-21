"""Cross-check the served official frames, course replays and saved BFS inputs."""
import argparse
import json
from pathlib import Path
import struct
from urllib.request import Request, ProxyHandler, build_opener

from register_courses import GAMES, PREVIOUS, course_folder, read, validated

http = build_opener(ProxyHandler({}))


def request(route, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    req = Request("http://127.0.0.1:8765/api/" + route, payload, {"Content-Type": "application/json"})
    with http.open(req, timeout=30) as reply:
        return json.load(reply)


def compare(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: served frame or engine state differs")


def action(session, native):
    return request("action", {"session": session, "action": native["id"], **(native.get("data") or {})})


def binary_path(path):
    raw = path.read_bytes()
    header = b"\x00ARC3\x01"
    if raw.startswith(header):
        return tuple(code for (code,) in struct.iter_unpack("<H", raw[len(header):]))
    return tuple(raw)


def code(native):
    coords = native.get("data") or {}
    if native["id"] == 6 and "x" in coords:
        return 0x1000 | coords["y"] << 6 | coords["x"]
    return native["id"]


def check_retained(game, token, frames):
    start = request("start", {"game_id": PREVIOUS[game], "level": 1, "session": token})
    token = start["session"]
    compare(start["frame"], frames[0]["pixels"], game + " retained start")
    for i, frame in enumerate(frames[1:], 1):
        moved = action(token, frame["arc_input"])
        if i == len(frames) - 1 and start["level_count"] > 1:
            compare((moved["level"], moved["levels_completed"]), (2, 1), game + " retained finish")
        else:
            compare((moved["frame"], moved["state"]), (frame["pixels"], frame["engine_state"]),
                    f"{game} retained move {i}")
    return token


def verify(game, catalog):
    folder = course_folder(game)
    course, lengths = validated(game)
    rows = read(folder / "stage7/replay_results.json")["levels"]
    expected = read(folder / "stage1/visual_probe_expected.json")
    official, = [r["id"] for r in catalog if r["category"] == "official" and r["id"].startswith(game + "-")]
    start = request("start", {"game_id": official})
    token = start["session"]
    compare(start["frame"], expected["initial"], official + " reset")
    moved = action(token, expected["action"])
    compare(moved["frame"], expected["after"], official + " reference action")
    if game in PREVIOUS:
        token = check_retained(game, token, rows[0]["frames"])

    course_id = game + "-visualcourse"
    paths = {binary_path(f) for f in (folder / "stage6").rglob("*.bin")}
    for row in rows:
        moves = tuple(code(frame["arc_input"]) for frame in row["frames"][1:])
        if moves not in paths:
            raise ValueError(f"No saved BFS path matches the engine replay for {row['id']}")
    # Open all levels independently as a user can via the Level selector.
    for n, row in enumerate(rows, 1):
        start = request("start", {"game_id": course_id, "level": n, "session": token, "reload": n == 1})
        token = start["session"]
        compare((start["level"], start["level_count"], start["frame"]),
                (n, len(rows), row["frames"][0]["pixels"]), row["id"] + " direct start")

    start = request("start", {"game_id": course_id, "level": 1, "session": token})
    token = start["session"]
    for n, row in enumerate(rows, 1):
        frames = row["frames"]
        for step, frame in enumerate(frames[1:], 1):
            actual = action(token, frame["arc_input"])
            if step == len(frames) - 1 and n < len(rows):
                compare((actual["level"], actual["frame"], actual["levels_completed"]),
                        (n + 1, rows[n]["frames"][0]["pixels"], n), row["id"] + " advance")
            else:
                compare((actual["level"], actual["frame"], actual["state"]),
                        (n, frame["pixels"], frame["engine_state"]), f"{row['id']} move {step}")
    compare((actual["state"], actual["levels_completed"]), ("WIN", len(rows)), "campaign finish")
    reset = request("action", {"action": 0, "session": token})
    compare((reset["level"], reset["frame"]), (1, rows[0]["frames"][0]["pixels"]), "campaign reset")
    print(game, course["title"], lengths, "reference/direct selection/BFS/campaign WIN/reset passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="*", default=list(GAMES))
    catalog = request("games")
    for game in parser.parse_args().games:
        verify(game, catalog)
