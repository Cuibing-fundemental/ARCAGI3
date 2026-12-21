"""Materialize readable training rows from the exact inputs, with links to raw teacher attempts."""
import argparse
import json
import os
import datetime
from collections import Counter
from common9 import check, OUT, LEVELS, read_json, sha
from teacher9 import cached, cache_path, classify, CHARS, MODEL, fingerprint
from reach4_metric import score

def write_jsonl(folder,name,rows):
    path=folder/name
    tmp=folder/(name+".part")
    with tmp.open("w",encoding="utf-8") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    tmp.replace(path)
    return dict(records=len(rows),sha256=sha(path),bytes=path.stat().st_size)

def export(final):
    from freeze9 import selection
    selected=selection() if final else None
    if not final and (OUT/"cutoff.json").exists():raise RuntimeError("Snapshot frozen")
    os.umask(0o077)
    check()
    rows=read_json(OUT/"suffix.json")
    assert len(rows)==2303
    directory=OUT/"sft"/("final" if final else "partial")
    directory.mkdir(parents=True,exist_ok=True)
    direct,teacher,index=[],[],[]
    counts=Counter()
    supervised={}
    for r in rows:
        key,t,k=r["key"],r["t"],r["k"]
        m=len(LEVELS[key]["path"])
        assert LEVELS[key]["split"]=="train" and k==m-t and k<=20
        tags=dict(key=key,t=t,remaining=k)
        if r["rule_target"]:
            counts["rule"]+=1
            direct.append(tags|dict(task="rule",text=r["rule_prompt"],choices=r["rule_choices"],
                                    targets=r["rule_target"],weight=.5,enable_thinking=False))
        gain=(score(m,k)-score(m,k-1))/10
        weight=1.+min(gain,2.)+int(k<=5)+int(k==1)+.5*int(r["switch"])
        counts["action"]+=1
        direct.append(tags|dict(task="action",text=r["text"],choices=r["choices"],targets=r["target"],
                                weight=weight,penalty=r["penalty"],enable_thinking=False))
        if selected is not None and (key,t) not in selected:continue
        if not cache_path(r).exists():continue
        d=cached(r)
        status=classify(r,d)
        counts["received"]+=1
        counts[status]+=1
        if status=="invalid_action":counts["malformed" if not CHARS.fullmatch(d["answer"]) else "outside_menu"]+=1
        index.append(tags|dict(status=status,raw_id=d["raw_id"],finish=d["finish"],
                             completion_tokens=d["completion_tokens"],prompt_sha=d["prompt_sha"]))
        if status!="accepted":continue
        assert d["finish"]=="stop" and d["prompt_sha"]==fingerprint(r["text"])
        text=d["reasoning"]
        answer=d["answer"]
        teacher.append(tags|dict(task="reasoning",model=MODEL,enable_thinking=True,raw_id=d["raw_id"],
                         messages=[dict(role="user",content=r["text"]),
                                   dict(role="assistant",reasoning_content=text,content=answer)],
                         weight=weight,choices=r["choices"],targets=r["target"]))
        supervised[key,t]=(text,answer,d["prompt_sha"])
    if final:
        assert len(index)==len(selected)==463 and len(teacher)==194
        matches=read_json(OUT/"verified.json")
        assert len(matches)==len(teacher)
        assert supervised=={(d["key"],d["t"]):(d["reasoning"],d["answer"],d["prompt_sha"]) for d in matches}
    assert len(direct)==4199
    names={"direct.jsonl":direct,"reasoning.jsonl":teacher,"selection.jsonl":index}
    files={n:write_jsonl(directory,n,items) for n,items in names.items()}
    meta=dict(status="complete" if final else "partial",created_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        counts=dict(counts),files=files,suffix_sha=sha(OUT/"suffix.json"),verified_sha=sha(OUT/"verified.json") if final else None,
        pending=0 if final else len(rows)-len(index),unselected=len(rows)-len(index),training_groups=len(direct),auxiliary_rows=len(teacher))
    tmp=directory/"index.tmp"
    tmp.write_text(json.dumps(meta,indent=2))
    tmp.replace(directory/"index.json")
    print("Dataset",directory,meta["status"],dict(counts),meta["pending"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true")
    export(parser.parse_args().final)
