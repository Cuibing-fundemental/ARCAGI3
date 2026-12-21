"""Package native game frames as a local, read-only handoff report."""
import base64
import json
import sys
import struct
import zlib
from pathlib import Path
from multiprocessing import get_context
from measure import PALETTE, chunk
from world import HERE, Episode, digest, keys, LEVELS, read_json

ROOT = Path(__file__).resolve().parent
RAW = HERE / "runs/windows357"
TAGS = ["main4/base", "main4/sft", "main9/base", "main9/sft",
        "controls/repeat", "controls/nearest", "controls/random"]
WINDOWS = (3, 5, 7)
TEMP = ROOT / "tmp/pdfs/handoff-data.json"


def encode(frame):
    assert frame.shape == (64, 64) and 0 <= frame.min() <= frame.max() < 16
    header = struct.pack(">IIBBBBB", 64, 64, 8, 3, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in frame)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"PLTE", bytes.fromhex("".join(PALETTE)))
           + chunk(b"IDAT", zlib.compress(rows, 7)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def replay(item):
    key, k, records = item
    prefix = max(0, len(LEVELS[key]["path"]) - k)
    unique = {}
    starts = set()
    pack = dict(k=k, key=key, src=LEVELS[key]["source"], length=len(LEVELS[key]["path"]),
                prefix=prefix, limit=records[0]["limit"], series=[])
    path = LEVELS[key]["path"]
    pack["history"] = path[max(0, prefix-3):prefix]
    for rec in [None] + records:
        e = Episode(key).prefix(prefix)
        if rec is not None:
            assert rec["key"] == key and rec["prefix"] == prefix
            assert rec["start"] == digest(e.grid)
            assert rec["limit"] == pack["limit"] and rec["tail"] == k
        route = path[prefix:] if rec is None else [t[0] for t in rec["steps"]]
        states = []
        for i in range(len(route) + 1):
            if i:
                e.play(route[i - 1])
            h = digest(e.grid)
            if h not in unique:
                unique[h] = encode(e.grid)
            states.append(h)
            if i and rec is not None:
                assert h == rec["steps"][i-1][1]
        starts.add(states[0])
        status = rec["status"] if rec else "advance"
        assert e.status == status or (e.status == "running" and status == "cutoff" and len(route) == pack["limit"])
        pack["series"].append(dict(actions=route, frames=states, status=status))
    assert len(starts) == 1
    return pack, unique


def data():
    todo = []
    for k in WINDOWS:
        sets = [read_json(RAW / tag / f"test-tail{k}.json") for tag in TAGS]
        assert all([r["key"] for r in entries] == keys("test") for entries in sets)
        todo.extend((key, k, [s[i] for s in sets]) for i, key in enumerate(keys("test")))
    records = []
    images = []
    ix = {}
    with get_context("fork").Pool(5, maxtasksperchild=18) as workers:
        for pack, local in workers.imap(replay, todo, chunksize=3):
            for h, image in local.items():
                if h not in ix:
                    ix[h] = len(images)
                    images.append(image)
                else:
                    assert images[ix[h]] == image
            for r in pack["series"]:
                r["frames"] = [ix[h] for h in r["frames"]]
            records.append(pack)
    assert len(records) == 531
    counts = read_json(ROOT / "evidence/windows357.json")["checks"]
    for i, tag in enumerate(TAGS, 1):
        for k in WINDOWS:
            traces = [p["series"][i] for p in records if p["k"] == k]
            assert len(traces) == counts[f"{k}/{tag}"]["episodes"]
            assert sum(len(t["actions"]) for t in traces) == counts[f"{k}/{tag}"]["steps"]
            assert sum(t["status"] == "advance" for t in traces) == counts[f"{k}/{tag}"]["won"]
    print("Verified paired handoffs", len(records), "unique frames", len(images), flush=True)
    TEMP.parent.mkdir(parents=True, exist_ok=True)
    TEMP.write_text(json.dumps(dict(records=records, images=images), separators=(",", ":")))


def render():
    template = (ROOT / "viewer.html").read_text(encoding="utf-8")
    assert template.count("<!--DATA-->") == 1
    report = template.replace("<!--DATA-->", TEMP.read_text().replace("</","<\\/"))
    path = ROOT / "output/ARCAGI3-SFT-review.html"
    path.write_text(report, encoding="utf-8")
    print("Wrote", path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        data()
    if "--data" not in sys.argv:
        render()
