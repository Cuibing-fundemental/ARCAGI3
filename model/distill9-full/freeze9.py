"""Rebuild the user-selected cutoff offline. No collection is performed."""
import json
import os
from common9 import OUT, HOME, sha, save, check, read_json
from teacher9 import cached, classify, summarize

N=463
ACCEPTED=194
CUTOFF_SHA="d7728bcce2c25f2d85a365c96b7d0ae278c47b1c635f77aaa5fc5e2272f08d3b"
ROOT=OUT/"sft/partial"

def selection():
    path=ROOT/"selection.jsonl"
    assert sha(path)==CUTOFF_SHA
    batch=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(batch)==N and sum(r["status"]=="accepted" for r in batch)==ACCEPTED
    return {(r["key"],r["t"]):r for r in batch}

def main():
    os.umask(0o077)
    check()
    rows=read_json(OUT/"suffix.json")
    allowed=selection()
    assert len(rows)==2303 and len(allowed)==N
    snapshot=[r for r in rows if (r["key"],r["t"]) in allowed]
    assert len(snapshot)==N
    for r in snapshot:
        rec=allowed[r["key"],r["t"]]
        d=cached(r)
        assert rec["raw_id"]==d["raw_id"] and rec["status"]==classify(r,d)
        assert rec["completion_tokens"]==d["completion_tokens"] and rec["prompt_sha"]==d["prompt_sha"]
    summary=summarize(snapshot,True)
    assert summary["accepted"]==ACCEPTED and summary["output"]==12423313
    details=read_json(OUT/"teacher_summary.json")
    details.update(cutoff_sha256=CUTOFF_SHA,eligible_actions=2303,source="frozen_snapshot",
                   snapshot_utc=read_json(ROOT/"index.json")["created_utc"],freeze_source=sha(__file__))
    save(OUT/"teacher_summary.json",details)
    save(OUT/"cutoff.json",dict(selection_sha256=CUTOFF_SHA,teacher_count=N,accepted=ACCEPTED,
        verified_sha256=sha(OUT/"verified.json"),ids=[r["raw_id"] for r in allowed.values()]))
    print("Frozen",N,ACCEPTED,sha(OUT/"verified.json"))

if __name__=="__main__":
    main()
