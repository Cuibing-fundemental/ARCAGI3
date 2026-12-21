"""Build held-out binary transition probes from native ARC replays."""
import collections
import hashlib
import itertools
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIPE = ROOT.parents[1] / "benchmark/data/runtime"
sys.path.insert(0, str(PIPE))
from pipeline_new.common import load_module, read_json
from pipeline_new.actions import encode_click, decode_click
from arcengine import ARCBaseGame, ActionInput, GameAction

SETS = PIPE / "resources/visual-sets"
ENVS = PIPE.parent
PATHS = read_json(ENVS / "annotations" / "official_paths.json")
ANCHORS = read_json(ENVS / "annotations" / "official_anchors.json")


def digest(board):
    return hashlib.sha256(np.asarray(board, dtype=np.uint8).tobytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value,stream,separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def action_input(a):
    if a >= 4096:
        x, y = decode_click(a)
        return ActionInput(id=GameAction.ACTION6, data={"x": x, "y": y})
    return ActionInput(id=GameAction.from_id(a))


def run_step(engine, a, source, initial_level):
    cmd = engine.to_arc_action(a) if source == "custom" else action_input(a)
    res = engine.perform_action(cmd, raw=True)
    won = res.levels_completed > initial_level or engine.level_index > initial_level or res.state.value == "WIN"
    status = "advance" if won else "lost" if res.state.value == "GAME_OVER" else "running"
    return np.array(res.frame[-1], dtype=np.uint8), status


def branch_step(engine, a, source, index):
    # Some game scripts mutate module-level objects. A process fork preserves the
    # exact prefix and prevents a counterfactual from changing later replays.
    rd, wr = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rd)
        try:
            grid, status = run_step(engine, a, source, index)
            with os.fdopen(wr, "wb") as pipe:
                pipe.write(status.encode() + b"\n" + grid.tobytes())
            os._exit(0)
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
    os.close(wr)
    with os.fdopen(rd, "rb") as pipe:
        status = pipe.readline().strip().decode()
        raw = pipe.read()
    _, code = os.waitpid(pid, 0)
    if code or len(raw) != 4096:
        raise RuntimeError("Isolated transition failed")
    return np.frombuffer(raw, dtype=np.uint8).reshape(64,64), status


def snapshots(source, game):
    if source == "official":
        folder, = (ENVS / source / game).iterdir()
        module = load_module(folder / (game + ".py"))
        cls, = [c for c in vars(module).values() if isinstance(c, type) and c.__module__ == module.__name__ and issubclass(c, ARCBaseGame)]
        records = sorted((k, v) for k, v in PATHS.items() if k.startswith(game + "-"))
        for i, (key, record) in enumerate(records):
            eng = cls()
            reset = eng.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            if i:
                eng._score = i
                eng.set_level(i)
                grid = eng.camera.render(eng.current_level.get_sprites())
            else:
                grid = reset.frame[-1]
            assert ANCHORS[key]["verified"] and digest(grid) == ANCHORS[key]["initial_frame"], key
            yield "support" if i < (len(records) + 1) // 2 else "test", key, eng, np.array(grid), record["actions"], None
    else:
        for variant in "abc":
            mod = load_module(ENVS / source / game / ("set" + variant) / (game + ".py"))
            course = read_json(SETS / game / ("playable-" + variant + ".json"))
            for i, (spec, rec, limit) in enumerate(zip(course["levels"], course["verification"], course["input_limits"], strict=True)):
                eng = mod.create_adapter(mod.create_game(), [spec], 0)
                eng.set_level_input_limits([limit])
                reset = eng.perform_action(ActionInput(id=GameAction.RESET), raw=True)
                key = f"{game}-{variant}-{i+1:02d}"
                grid = np.array(reset.frame[-1])
                assert digest(grid) == rec["frame_hashes"][0], key
                yield "support" if variant == "a" else "test", key, eng, grid, rec["actions"], rec["frame_hashes"]


def color_stats(grid):
    y, x = np.indices(grid.shape)
    colors = grid.ravel()
    count = np.bincount(colors, minlength=16)
    return count, np.bincount(colors, weights=x.ravel(), minlength=16), np.bincount(colors, weights=y.ravel(), minlength=16)


def is_binary(field):
    return field in ("level advances", "screen changes", "clicked pixel changes color") or field.startswith("all pixels")


def describe(before, after, status, initial_stats, action):
    values = {"level advances": int(status == "advance"), "screen changes": int(np.any(before != after))}
    if action >= 4096:
        cx, cy = decode_click(action)
        values["clicked pixel changes color"] = int(before[cy,cx] != after[cy,cx])
    n, x, y = initial_stats
    m, u, v = color_stats(after)
    for c in np.flatnonzero(n):
        c = int(c)
        values[f"pixel count of color {c}"] = int(np.sign(m[c] - n[c]))
        shifts = set()
        if m[c] == n[c] and (x[c] != u[c] or y[c] != v[c]):
            yy, xx = np.where(before == c)
            vv, uu = np.where(after == c)
            dx, dy = uu[0]-xx[0], vv[0]-yy[0]
            if np.all(uu-xx == dx) and np.all(vv-yy == dy):
                if dx: shifts.add("right" if dx > 0 else "left")
                if dy: shifts.add("down" if dy > 0 else "up")
        for direction in ("right","left","up","down"):
            values[f"all pixels of color {c} translate together {direction}"] = int(direction in shifts)
        for axis, old, new in (("x", x, u), ("y", y, v)):
            # A vanished color has no centroid, encoded separately from zero movement.
            values[f"mean {axis} of color {c}"] = int(np.sign(new[c] * n[c] - old[c] * m[c])) if m[c] else 2
    return values


def collect(source, game):
    rows = []
    replayed = 0
    for split, key, eng, grid, path, hashes in snapshots(source, game):
        rng = random.Random(key)
        index = eng.level_index
        targets = {0, len(path) // 3, 2 * len(path) // 3, len(path) - 1}
        for t, actual in enumerate(path):
            if split=="test" and t in targets:
                start = digest(grid)
                options = [actual]
                legal = list(eng.get_actions() if source == "custom" else eng._available_actions)
                options += [a for a in legal if a < 4096 and a not in (0, 6)]
                if source == "custom" and 6 in legal and not eng.game_model.coordinate_clicks:
                    options.append(6)
                if 6 in legal or any(a >= 4096 for a in legal):
                    # Representative visible click targets per color, plus the recorded click.
                    for c in np.unique(grid):
                        ys, xs = np.where(grid == c)
                        j = rng.randrange(len(xs))
                        a = encode_click(int(xs[j]), int(ys[j]))
                        generic_click = 6 in legal and (source == "official" or eng.game_model.coordinate_clicks)
                        if generic_click or a in legal:
                            options.append(a)
                    if source == "custom":
                        options += rng.sample([a for a in legal if a >= 4096], min(5, sum(a >= 4096 for a in legal)))
                stats = color_stats(grid)
                for a in dict.fromkeys(options):
                    if a >= 4096:
                        x, y = decode_click(a)
                        cue = f"click color {int(grid[y,x])}"
                    else:
                        cue = f"button {a}"
                    after, status = branch_step(eng, a, source, index)
                    rows.append(dict(split=split, level=key, step=t, frame=start, action=a,
                                     cue=cue, status=status, after=digest(after), recorded=a == actual,
                                     values=describe(grid, after, status, stats, a)))
            before = grid
            grid, status = run_step(eng, actual, source, index)
            if split=="support":
                if actual>=4096:
                    x,y=decode_click(actual)
                    cue=f"click color {int(before[y,x])}"
                else:
                    cue=f"button {actual}"
                rows.append(dict(split=split,level=key,step=t,frame=digest(before),action=actual,
                                 cue=cue,status=status,after=digest(grid),recorded=True,
                                 values=describe(before,grid,status,color_stats(before),actual)))
            if hashes:
                assert digest(grid) == hashes[t+1], (key, t)
            assert (status == "advance") == (t == len(path)-1), (key, t, status)
        replayed += 1
    return rows, replayed


def positive(row, field, sign):
    return int(row["values"][field] == sign)


def build(source, game, rows):
    rng = random.Random("transition-v1/" + source + "/" + game)
    support = [r for r in rows if r["split"] == "support"]
    blocked = {r["frame"] for r in support}
    test = [r for r in rows if r["split"] == "test" and r["frame"] not in blocked]
    cues = collections.defaultdict(list)
    for r in support:
        cues[r["cue"]].append(r)
    candidates = []
    for field in sorted(set().union(*(r["values"] for r in support))):
        for sign in ([1] if is_binary(field) else [1,-1]):
            groups = [[], []]
            for cue, rr in cues.items():
                eligible = [r for r in rr if field in r["values"]]
                seen = {r["frame"] for r in eligible}
                if len(seen) < 2:
                    continue
                counts = collections.Counter(positive(r, field, sign) for r in eligible)
                label, count = counts.most_common(1)[0]
                if count / len(eligible) >= 0.8:
                    consistent = [r for r in eligible if positive(r, field, sign) == label]
                    groups[label].append((cue, consistent, {r["frame"] for r in consistent}))
            for (ca, ra, sa), (cb, rb, sb) in itertools.product(*groups):
                if min(len(sa),len(sb)) < 2:
                    continue
                sample=[]
                for rr in (ra,rb):
                    ordered=rr.copy()
                    rng.shuffle(ordered)
                    first=ordered[0]
                    other=[r for r in ordered if r["frame"]!=first["frame"]]
                    second=next((r for r in other if r["level"]!=first["level"]),other[0])
                    sample.extend((first,second))
                priority = 3 if field == "level advances" else 2 if field.startswith("all pixels") else 1 if field == "clicked pixel changes color" else 0
                rank = (priority, min(len(sa),len(sb)), len({r["level"] for r in sample}), rng.random())
                candidates.append((rank, field, sign, ca, cb, sample))
    rules = []
    fields = set()
    pairs = set()
    for rank, field, sign, ca, cb, sample in sorted(candidates, reverse=True):
        if field in fields or (ca, cb) in pairs or (cb, ca) in pairs:
            continue
        # Only presence of the measured feature and action cues is used for test eligibility.
        groups = collections.defaultdict(dict)
        for r in test:
            if r["cue"] in (ca, cb) and field in r["values"]:
                groups[r["frame"]].setdefault(r["cue"], r)
        eligible = [v for v in groups.values() if len(v) == 2]
        rng.shuffle(eligible)
        if not eligible:
            continue
        chosen = [eligible[0]]
        other = [v for v in eligible[1:] if v[ca]["level"] != chosen[0][ca]["level"]]
        chosen += (other or eligible[1:])[:1]
        query = [r for pair in chosen for r in pair.values()]
        rng.shuffle(query)
        fields.add(field)
        pairs.add((ca, cb))
        rules.append(dict(field=field,sign=sign,support=sample,test=query))
        if len(rules) == 3:
            break
    return rules


if __name__ == "__main__":
    target = HERE / "data"
    target.mkdir(exist_ok=True)
    for source in ("official", "custom"):
        if len(sys.argv) > 1 and source not in sys.argv[1:]:
            continue
        for folder in sorted((ENVS / source).iterdir()):
            out = target / (source + "-" + folder.name + ".json")
            if out.exists():
                continue
            rows, levels = collect(source, folder.name)
            rules = build(source, folder.name, rows)
            save(out, dict(source=source,game=folder.name,levels=levels,branch_count=len(rows),rules=rules))
            print(out.stem, levels, len(rows), len(rules), flush=True)
