"""Check visual evidence in actual ARC engine replay frames."""
import os
from pathlib import Path

from pipeline_new.common import read_json, write_json

work = Path(os.environ["WORK_ROOT"])
replays = read_json(work / "replay_results.json")
check_ids = []


def load_frames(key):
    return read_json(work / "frames" / (key + ".json"))["frames"]


for result in replays["levels"]:
    series = read_json(work / result["frames"])["frames"]
    assert len(series) == result["action_count"] + 1
    for entry in series:
        assert len(entry["pixels"]) == 64
        assert all(len(row) == 64 and all(type(p) is int and 0 <= p <= 15 for p in row)
                   for row in entry["pixels"])
    assert series[-1]["state"]["matches"] == [True] * series[-1]["state"]["dock_count"]
    assert series[-1]["engine_state"] == "WIN"
    assert series[0]["pixels"][1][3:61] == [5] * 58
    assert series[-1]["pixels"][1][3:61] == [11] * 58
check_ids.append("all-levels-frame-size-palette-and-final-highlight")

first, recoil, *_ = load_frames("A-3")
assert first["state"]["groups"][0]["handles"] == recoil["state"]["groups"][0]["handles"]
assert first["state"]["groups"][0]["center"] == recoil["state"]["groups"][0]["center"] == 1
assert first["pixels"][20][21] == recoil["pixels"][20][21] == 7
assert first["pixels"][7][4] == 4 and recoil["pixels"][7][4] == 7
assert first["pixels"][21][13] == 4 and recoil["pixels"][21][13] == 9
assert first["pixels"][23][22] == 8 and recoil["pixels"][23][22] == 5
assert first["pixels"][4][33] == 0 and recoil["pixels"][4][33] == 4
check_ids.extend(("position-restored-paint-retained", "pigment-sprite-removed-hazard-retained",
                  "action-and-strike-meters-respond"))

_, before_selection, after_selection, *_ = load_frames("B-3")
assert before_selection["state"]["selected"] == [0, 0]
assert after_selection["state"]["selected"] == [0, 1]
assert before_selection["pixels"][14][15] == 0 and after_selection["pixels"][14][15] == 5
assert before_selection["pixels"][12][36] == 5 and after_selection["pixels"][12][36] == 0
check_ids.append("handle-selection-highlight-moves-between-tracks")
write_json(work / "visual_audit.json",
           {"status": "passed", "source": "actual_arc_engine_replay_frames", "checks": check_ids})

