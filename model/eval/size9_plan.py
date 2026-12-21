"""Fixed split and shortest-path eligibility checks, independent of model weights."""
import collections
import hashlib
import random
from world import HERE, DS, DB, REMOTE, LEVELS, Episode, keys, read_json, digest

SFT_SHA = "76a91b3044200f246a6302c74f31b0bb25b7ffb0d4608d97fb1796a69f657de2"
MANIFEST = "948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3"
WINDOWS = (5,6,7,8,9,10)
EVAL = (5,7,10,3,6,8,9,0)
SFT = HERE / "runs/main9/epoch2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    assert sha(SFT / "adapter_model.safetensors") == SFT_SHA
    assert sha(DS / "manifest.json") == MANIFEST
    assert read_json(HERE / "runs/main9/selection.json")["epoch"] == 2


def certificate(k):
    row = LEVELS[k]
    assert row["source"] == "custom"
    game,v,i = k.split("-")
    folder = DB / ("designed" if REMOTE else "custom") / game
    course = read_json(folder / (("playable-" if REMOTE else "")+v+".json"))
    check = course["verification"][int(i)-1]
    assert row["path"] == check["actions"] and len(row["path"]) == check["bfs_steps"]
    assert check["expanded"] > 0 and check["native_win"] and check["native_reset"]
    assert check["frame_hashes"] == row["hashes"]
    return check


def verify_bfs():
    report = {}
    for k in keys("train"):
        r = LEVELS[k]
        if r["source"]!="custom" or len(r["path"])<=min(WINDOWS):
            continue
        cert = certificate(k)
        e = Episode(k)
        for i,act in enumerate(r["path"]):
            assert digest(e.grid) == cert["frame_hashes"][i]
            e.play(act)
        assert digest(e.grid) == cert["frame_hashes"][-1] and e.status == "advance"
        report[k] = {t:cert[t] for t in ("bfs_steps","expanded","native_win","native_reset")}
    assert len(report)==90 and len({LEVELS[k]["game"] for k in report})==13
    return report


def schedule(seed, width):
    rng = random.Random(seed)
    jobs = []
    for horizon in WINDOWS:
        eligible = [k for k in keys("train") if LEVELS[k]["source"]=="custom" and len(LEVELS[k]["path"]) > horizon]
        rng.shuffle(eligible)
        jobs.extend([(horizon, eligible[i:i+width]) for i in range(0,len(eligible),width)])
    assert sum(len(batch) for _,batch in jobs)==342
    return jobs


if __name__=="__main__":
    check_inputs()
    cases = verify_bfs()
    jobs = schedule(4711,6)
    print("Certified custom training set",len(cases), "families",len({k.split("-")[0] for k in cases}))
    print("Training windows", {n:sum(len(batch) for w,batch in jobs if w==n) for n in WINDOWS})
