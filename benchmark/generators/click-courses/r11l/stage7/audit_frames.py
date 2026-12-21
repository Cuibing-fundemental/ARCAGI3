"""Verify pointer payloads and visible feedback in actual ARC replay frames."""
import os
from pathlib import Path

from pipeline_new.actions import WIDE_ACTION_ENCODING, decode_click, encode_click, read_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.runtime import checked_action, checked_game, load_adapter, load_game

WORK = Path(os.environ["WORK_ROOT"])
CTX = PIPELINE_CONTEXT
replays = read_json(WORK / "replay_results.json")
checks = []


def frames(key):
    return read_json(WORK / "frames" / (key + ".json"))["frames"]


for result in replays["levels"]:
    source = Path(CTX["inputs"][str(result["actions_stage"])]) / result["actions_file"]
    decoded = [decode_click(action) for action in read_actions(source, result["action_count"])]
    assert result["action_encoding"] == WIDE_ACTION_ENCODING
    package = read_json(WORK / result["frames"])
    assert len(package["frames"]) == len(decoded) + 1
    for series in (package["frames"][1:], package["campaign_frames"]):
        assert len(series) == len(decoded)
        for (x, y), frame in zip(decoded, series):
            assert frame["arc_input"] == {"id": 6, "data": {"x": x, "y": y}}
            assert len(frame["pixels"]) == 64 and all(len(row) == 64 for row in frame["pixels"])
            assert all(type(p) is int and 0 <= p <= 15 for row in frame["pixels"] for p in row)
    final = package["frames"][-1]
    assert final["engine_state"] == "WIN"
    assert final["state"]["matches"] == [True] * final["state"]["dock_count"]
    assert final["pixels"][0][2:62] == [11] * 60
checks.append("official-paths-use-action6-with-coordinate-payloads-and-finish")

first, recoil, *_ = frames("A-3")
assert first["state"]["groups"][0]["handles"] == recoil["state"]["groups"][0]["handles"]
assert first["state"]["groups"][0]["center"] == recoil["state"]["groups"][0]["center"] == [0, 1]
assert first["pixels"][4][63] == 4 and recoil["pixels"][4][63] == 7
assert first["pixels"][20][3] == 4 and recoil["pixels"][20][3] == 9
assert first["pixels"][22][20] == 8 and recoil["pixels"][22][20] == 5
assert first["pixels"][18][18] == recoil["pixels"][18][18] == 7
assert first["pixels"][2][0] == 0 and recoil["pixels"][2][0] == 4
checks.extend(("position-restored-paint-retained", "pigment-removed-hazard-retained", "meters-respond"))

series = frames("B-3")
before, after = next((left, right) for left, right in zip(series, series[1:])
                     if left["state"]["selected"] != right["state"]["selected"])


def marker(frame, selected):
    group, handle = selected
    x, y = frame["state"]["groups"][group]["handles"][handle]
    return frame["pixels"][4 + 12 * y][6 + 12 * x]


assert marker(before, before["state"]["selected"]) == 0
assert marker(after, before["state"]["selected"]) != 0
assert marker(before, after["state"]["selected"]) != 0
assert marker(after, after["state"]["selected"]) == 0
checks.append("handle-selection-highlight-moves")

domain = load_game(CTX)
adapter = load_adapter(CTX)
example = read_json(Path(CTX["inputs"]["2"]) / "example_maps.json")["maps"][0]
engine = checked_game(adapter, domain, [example], 0)
state = domain.initial_game(example, 0)
arbitrary_clicks = [(0, 25), (1, 26)]
for x, y in arbitrary_clicks:
    action = encode_click(x, y)
    state = domain.transition(state, action)
    view = checked_action(engine, adapter, domain, state, action)
    assert view["arc_input"] == {"id": 6, "data": {"x": x, "y": y}}
assert domain.is_goal(state) and engine.get_state().groups[0].handles[0] == (0, 2)
checks.append("noncanonical-edge-clicks-snap-via-native-arc-actions")
write_json(WORK / "visual_audit.json",
           {"status": "passed", "source": "actual_arc_engine_replay_frames", "checks": checks,
            "arbitrary_native_clicks": [list(click) for click in arbitrary_clicks]})

