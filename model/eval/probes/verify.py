"""Independently replay every retained branch and materialize only public inputs."""
import collections
import random

import numpy as np

from build import HERE, branch_step, color_stats, describe, digest, is_binary, positive, read_json, run_step, save, snapshots


def predicate(rule):
    field = rule["field"]
    if is_binary(field):
        return field
    return field + (" increases" if rule["sign"] == 1 else " decreases")


def board_info(grid):
    n, x, y = color_stats(grid)
    thumb = ["".join(format(int(v), "x") for v in row) for row in grid[4::8,4::8]]
    return dict(overview="/".join(thumb), palette={int(c): [int(n[c]),round(float(x[c]/n[c]),1),round(float(y[c]/n[c]),1)] for c in np.flatnonzero(n)})


def prepare(doc):
    required = collections.defaultdict(dict)
    for rule in doc["rules"]:
        for row in rule["support"] + rule["test"]:
            required[row["level"]].setdefault(row["step"], {})[row["action"]] = row
    boards = {}
    for split, key, eng, grid, path, _ in snapshots(doc["source"], doc["game"]):
        if key not in required:
            continue
        initial = eng.level_index
        for step, a in enumerate(path):
            if step in required[key]:
                h = digest(grid)
                boards[h] = board_info(grid)
                for b, row in required[key][step].items():
                    assert h == row["frame"] and split == row["split"]
                    after, s = branch_step(eng, b, doc["source"], initial)
                    assert (digest(after), s, describe(grid, after, s, color_stats(grid), b)) == (row["after"], row["status"], row["values"])
            grid, _ = run_step(eng, a, doc["source"], initial)
            if step == max(required[key]):
                break
    rnd = random.Random("questions-v1/" + doc["source"] + "/" + doc["game"])
    keys = list("HJKMPRT")
    rnd.shuffle(keys)
    def action(r):
        if r["action"] >= 4096:
            from pipeline_new.actions import decode_click
            x,y = decode_click(r["action"])
            return f'{r["cue"]} at x{x} y{y}'
        return "key " + keys[r["action"]-1]
    rows = {"support":[], "test":[]}
    for i, rule in enumerate(doc["rules"]):
        for split in rows:
            for r in rule[split]:
                field = rule["field"]
                b = boards[r["frame"]]
                val = r["values"][field]
                metric = ""
                if "of color" in field:
                    c = int(field.split("of color ")[1].split()[0])
                    n,x,y = b["palette"][c]
                    metric = f"; color {c} currently has {n} pixels, center ({x},{y})"
                if split == "support":
                    change = (("yes" if val else "no") if is_binary(field)
                              else {-1:"decreased",0:"unchanged",1:"increased",2:"vanished (center undefined)"}[val])
                    obs = f'{action(r)} -> {field}: {change}'
                else:
                    obs = f'{action(r)} -> true or false: {predicate(rule)}?'
                rows[split].append(dict(rule=i, level=r["level"], step=r["step"], frame=r["frame"], screen=b["overview"], metric=metric,
                                        text=obs, correct=positive(r,field,rule["sign"]), cue=r["cue"], action=r["action"], recorded=r["recorded"]))
    rows["support"].sort(key=lambda r:(r["level"],r["step"],r["rule"]))
    rnd.shuffle(rows["test"])
    assert all(r["recorded"] for r in rows["support"])
    assert not ({r["frame"] for r in rows["support"]} & {r["frame"] for r in rows["test"]})
    assert not ({r["level"] for r in rows["support"]} & {r["level"] for r in rows["test"]})
    return dict(source=doc["source"],game=doc["game"],fields=[predicate(r) for r in doc["rules"]],**rows)


if __name__ == "__main__":
    dest = HERE / "items"
    dest.mkdir(exist_ok=True)
    for f in sorted((HERE / "data").glob("*.json")):
        out = dest / f.name
        if not out.exists() or not out.stat().st_size:
            doc = read_json(f)
            goal = read_json(HERE / "goals" / f.name)
            if goal:
                doc["rules"] = [r for r in doc["rules"] if r["field"] != "level advances"] + [goal]
            obj = prepare(doc)
            save(out, obj)
            print(out.stem, len(obj["test"]), flush=True)
