"""Build paired expert decisions and verify counterfactual repeats in the official engine."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import random
import sys

HERE = Path(__file__).resolve().parent
PRESET = HERE.parent
sys.path.insert(0, str(PRESET / "src"))
from mixed_env import arc_action, hx, native_code, observation, official_start
from probes import delta


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def records(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


PATHS = read(PRESET / "data/official_paths.json")
ANCHORS = read(PRESET / "data/anchors.json")
DIAG = PRESET.parents[1] / "diagnostics/official-switch-v1"
PANEL = {r["key"]: r for r in read(DIAG / "panel.json")}
CERT = read(DIAG / "click_cert.json")
OLD_FRAMES = {r["frame"] for r in records(PRESET / "data/teacher_actions.jsonl")}


def start(key):
    family, _, level = key.split("-")
    index = int(level[1:]) - 1
    engine, grid = official_start(family, index)
    assert hx(grid) == ANCHORS[key]["initial_frame"], key
    return engine, grid, index


def move(engine, index, action):
    result = engine.perform_action(arc_action(action), raw=True)
    won = result.levels_completed > index or engine.level_index > index or engine._state.value == "WIN"
    return result.frame[-1], "WIN" if won else engine._state.value


def prefix(key, n):
    engine, grid, index = start(key)
    for action in PATHS[key]["actions"][:n]:
        grid, state = move(engine, index, action)
        assert state == "NOT_FINISHED"
    return engine, grid, index


def repeat_outcome(key, t, h1):
    path = PATHS[key]["actions"]
    engine, grid, index = prefix(key, t + 1)
    assert hx(grid) == h1
    alternate = [path[t]] + path[t + 2:]
    state = "NOT_FINISHED"
    for j, action in enumerate(alternate, 1):
        if (6 if action >= 4096 else action) not in engine._available_actions:
            return {"state": "UNAVAILABLE", "step": j}
        _, state = move(engine, index, action)
        if state != "NOT_FINISHED":
            return {"state": state, "step": j}
    return {"state": state, "step": len(alternate)}


def sample_level(key):
    path = PATHS[key]["actions"]
    eng, grid, index = start(key)
    feedback = ""
    states = []
    for t, a in enumerate(path):
        legal = list(eng._available_actions)
        states.append({"board": hx(grid), "legal": legal, "obs": observation(grid, legal, path[:t], feedback)})
        before = grid.copy()
        grid, state = move(eng, index, a)
        assert state == ("WIN" if t == len(path) - 1 else "NOT_FINISHED"), key
        feedback = delta(before, grid) + " Status: " + state

    rng = random.Random(hashlib.sha256(key.encode()).digest())
    order = list(range(len(path) - 1))
    rng.shuffle(order)
    # The previously certified final pairs are always retained for the strict diagnostic.
    if key in PANEL:
        order.remove(len(path) - 2)
        order.insert(0, len(path) - 2)
    buckets = Counter()
    picked = []
    for t in order:
        a, b = path[t:t + 2]
        x, y = states[t:t + 2]
        endpoint = key in PANEL and t == len(path) - 2
        if x["board"] == y["board"] or (6 if a >= 4096 else a) not in y["legal"]:
            assert not endpoint
            continue
        fresh = not ({x["board"], y["board"]} & OLD_FRAMES)
        if key in PANEL and not endpoint and not fresh:
            continue
        kind = "switch" if a != b else "repeat"
        bucket = ("panel_" if endpoint else "") + kind
        limit = (4 if key in PANEL else 8) if kind == "switch" else 2
        if buckets[bucket] >= limit:
            continue
        counter = repeat_outcome(key, t, y["board"]) if kind == "switch" else None
        if counter and counter["state"] == "WIN":
            assert not endpoint
            continue
        if endpoint:
            c = PANEL[key]
            assert (a, b, x["board"], y["board"]) == (c["a"], c["b"], c["hash0"], c["hash1"])
            if kind == "switch":
                assert not c["winning_fixed_buttons"]
                if 6 in c["legal"]:
                    assert CERT[key]["tested"] == 4096 and CERT[key]["witness"] is None
        row = dict(id=f"{key}/{t}", key=key, step=t, a=a, b=b, first=x, second=y,
                   bucket=bucket, counterfactual=counter, fresh=fresh)
        picked.append(row)
        buckets[bucket] += 1
    return picked


def build():
    with ProcessPoolExecutor(max_workers=5) as pool:
        groups = list(pool.map(sample_level, sorted(PATHS)))
    all_pairs = [r for group in groups for r in group]
    test = [r for r in all_pairs if r["key"] in PANEL]
    test_hashes = {r[s]["board"] for r in test for s in ("first", "second")}
    train = [r for r in all_pairs if r["key"] not in PANEL and
             not any(r[s]["board"] in test_hashes for s in ("first", "second"))]
    train_keys = sorted(set(PATHS) - set(PANEL))
    assert len(PANEL) == 36 and len(train_keys) == 147
    assert not {r["key"] for r in train} & {r["key"] for r in test}
    assert len({r["id"] for r in train + test}) == len(train) + len(test)
    ct = Counter(r["bucket"] for r in test)
    assert ct["panel_switch"] == 28 and ct["panel_repeat"] == 8 and ct["switch"] and ct["repeat"]
    write(HERE / "train.json", train)
    write(HERE / "test.json", test)
    info = {"train_levels": train_keys, "test_levels": sorted(PANEL),
            "train_counts": dict(Counter(r["bucket"] for r in train)), "test_counts": dict(ct),
            "training_levels_with_pairs": len({r["key"] for r in train}),
            "cross_split_removed": len(all_pairs)-len(test)-len(train),
            "old_seen_states_strict": sum(r[s]["board"] in OLD_FRAMES for r in test
                                          if r["bucket"] == "panel_switch" for s in ("first","second")),
            "sha256": {p:hashlib.sha256((HERE / p).read_bytes()).hexdigest() for p in ("train.json","test.json")}}
    write(HERE / "split.json", info)
    print("Pair dataset ready", info["train_counts"], info["test_counts"], flush=True)


if __name__ == "__main__":
    build()

