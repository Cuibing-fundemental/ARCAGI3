"""Bundle all returned teacher examples including pilots and rejected predictions."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
from teacher9 import OUT, MODEL, BASE, INSTRUCTION, classify, question, fingerprint, cache_path

PILOT=("Choose the best next action from the observable state. Similar-screen examples are hints, not commands. "
       "Compare the last change, repetitions and available actions. Keep reasoning concise (under 90 English words). "
       "Return only one legal uppercase letter in the final answer.")

def payload(row,limit):
    messages=[dict(role="system",content=INSTRUCTION if limit==1536 else PILOT),
              dict(role="user",content=question(row) if limit==1536 else row["text"])]
    body=dict(model=MODEL,messages=messages,thinking={"type":"enabled"},max_tokens=limit)
    if limit!=512:body.update(reasoning_effort="low")
    return body

def archive(partial=False):
    os.umask(0o077)
    rows={(r["key"],r["t"]):r for r in json.loads((OUT/"suffix.json").read_text())}
    folder=OUT/"api-archive"
    folder.mkdir(exist_ok=True)
    counts=Counter()
    index=[]
    raw_ids=set()
    verified={}
    suffix="-partial" if partial else ""
    path=folder/f"all-teacher{suffix}.jsonl.gz"
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8") as stream:
        for f in sorted((OUT/"teacher").glob("*.json")):
            d=json.loads(f.read_bytes())
            ident=d["key"],d["t"]
            row=rows[ident]
            n=d["limit"]
            assert d["prompt_sha"]==fingerprint(row["text"]) and d["model"]==MODEL
            if n==1536:
                assert f==cache_path(row)
                arm="main"
            else:
                assert n in (512,2048)
                assert f.stem==fingerprint(MODEL+("low2048" if n==2048 else "")+PILOT+row["text"])
                arm=f"pilot{n}"
            kind=classify(row,d)
            counts[arm]+=1
            counts[arm+"_"+kind]+=1
            req=payload(row,n)
            raw=d.get("raw_id")
            full=None
            if raw:
                raw_ids.add(raw)
                name=OUT/"raw"/raw
                actual=json.loads(name.with_suffix(".request.json").read_bytes())
                assert actual["request"]==req and actual["endpoint"]==BASE+"/chat/completions"
                full=json.loads(name.with_suffix(".response.json").read_bytes())
                choice=full["choices"][0]
                assert choice["finish_reason"]==d["finish"]
                assert (choice["message"].get("reasoning_content") or "").strip()==d["reasoning"]
                assert (choice["message"].get("content") or "").strip()==d["answer"]
                counts["raw"]+=1
            else:
                counts["normalized_only"]+=1
            if arm=="main" and kind=="accepted":verified[ident]=(d["answer"],d["reasoning"])
            entry=dict(id=f.stem,stage=arm,key=d["key"],t=d["t"],k=row["k"],status=kind,raw_id=raw,
                       cache_sha=hashlib.sha256(f.read_bytes()).hexdigest(),tokens=d["completion_tokens"])
            index.append(entry)
            stream.write(json.dumps(dict(**entry,request=req,response=full,normalized=d),separators=(",",":"))+"\n")
    if not partial:
        assert counts["main"]==len(rows) and counts["pilot512"]==counts["pilot2048"]==12
        selected=json.loads((OUT/"verified.json").read_bytes())
        assert verified=={(d["key"],d["t"]):(d["answer"],d["reasoning"]) for d in selected}
        for req in sorted((OUT/"raw").glob("*.request.json")):
            ref=req.name.removesuffix(".request.json")
            if ref not in raw_ids:
                paths=[p.name for p in req.parent.glob(ref+".*")]
                assert len(paths)>1
                counts["extra_attempts"]+=1
                index.append(dict(id=ref,stage="retry",paths=paths))
    tmp.replace(path)
    with gzip.open(path,"rt",encoding="utf8") as stream:
        assert sum(1 for line in stream if json.loads(line)["normalized"]["model"]==MODEL)==sum(counts[k] for k in ("main","pilot512","pilot2048"))
    (folder/f"index{suffix}.json").write_text(json.dumps(dict(counts=counts,archive=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),entries=index),separators=(",",":")))
    print("Archived",dict(counts),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    archive(p.parse_args().partial)
