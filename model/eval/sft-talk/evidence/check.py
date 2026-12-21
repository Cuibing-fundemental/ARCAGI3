"""Recalculate counts and paired changes from the bundled CSV without the game runtime."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda name: json.loads((ROOT / name).read_text(encoding="utf-8"))
data = read("windows357.json")
study = read("training.json")
with (ROOT / "windows357.csv").open(encoding="utf-8-sig", newline="") as stream:
    records = list(csv.DictReader(stream))
assert len(records) == 531
ids = {r["key"] for r in records}
assert len(ids) == 177
assert sum(e["steps"] for e in data["checks"].values()) == 18162
assert sum(e["episodes"] for e in data["checks"].values()) == 3717
assert sum(e["steps"] for k, e in data["checks"].items() if "/main" in k) == 10366
assert sum(s["examples"] for s in study["sources"].values()) == 6221
assert sum(s["rules"] for s in study["sources"].values()) == 2886
assert sum(s["kept"] for s in study["sources"].values()) == 3335
assert sum(s["steps"]-s["kept"] for s in study["sources"].values()) == 267
for w in ("3", "5", "7"):
    k = int(w)
    summary = data["results"][w]
    rows = [r for r in records if r["window"] == w]
    assert len(rows) == 177 and {r["key"] for r in rows} == ids
    for row in rows:
        length = int(row["ref_len"])
        assert int(row["prefix"]) == max(0, length-k)
        assert 0 < int(row["limit"]) <= k
        assert re.fullmatch("[0-9a-f]{64}", row["start_sha256"])
        actions = row["reference"].split()
        assert len(actions) == min(k, length)
        assert row["end_type"] == ("shorter" if length < k else "identical" if len(set(actions)) == 1 else "switched")
    groups = {
        "all": rows,
        "common_long": [r for r in rows if int(r["ref_len"]) > 7],
        "with_prefix": [r for r in rows if int(r["prefix"])],
        "from_start": [r for r in rows if not int(r["prefix"])],
    }
    for label in ("identical", "switched", "shorter", "official", "custom"):
        groups[label] = [r for r in rows if label in (r["source"], r["end_type"])]
    assert [len(groups[s]) for s in ("official","custom","common_long")] == [87,90,132]
    for item, report in data["checks"].items():
        if not item.startswith(w+"/"):
            continue
        tag = item.split("/", 1)[1].replace("/", "_")
        assert all(r[tag+"_won"] in ("0", "1") for r in rows)
        assert all(0 < len(r[tag+"_moves"].split()) <= int(r["limit"]) for r in rows)
        assert sum(len(r[tag+"_moves"].split()) for r in rows) == report["steps"]
        wins = sum(int(r[tag+"_won"]) for r in rows)
        assert wins == report["won"]
        if tag.startswith("controls_"):
            assert wins == summary["controls"][tag.split("_")[1]]
    for size in ("4", "9"):
        for name, subset in groups.items():
            case = summary[size][name]
            assert case["count"] == len(subset)
            won = {}
            for stage in ("base","sft"):
                col = f"main{size}_{stage}_won"
                won[stage] = {r["key"] for r in subset if r[col] == "1"}
                assert len(won[stage]) == case[stage]
            assert won["sft"] - won["base"] == set(case["gained"])
            assert won["base"] - won["sft"] == set(case["lost"])
            assert len(won["sft"]) - len(won["base"]) == case["net"]
        scores = summary[size]["all"]
        print(f"Window {w}, {size}B: {scores['base']} -> {scores['sft']} of 177, net {scores['net']:+d}")
    example = next(r for r in rows if r["key"] == "ls20-c-04")
    assert int(example["prefix"]) == 26 - k
    assert example["main4_sft_moves"] == {3:"L L L",5:"L L L L L",7:"U U R D D D D"}[k]
    assert int(example["main4_sft_won"]) == int(k!=7)
    print("Controls:", summary["controls"])
print("Verified 531 handoff records, 3,717 trajectories and 18,162 actions.")
