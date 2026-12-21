"""Verify all handoff episodes locally and compute within-level comparison tables."""
import csv
import sys
import json
import hashlib
from pathlib import Path
from collections import Counter
from multiprocessing import get_context
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from world import LEVELS, Episode, HERE, read_json, keys, digest
from perception import action_text
from verify import verify_task
from analyze import paired
from play import evaluate
from measure import board
from repeat_policy import run_repeat

OUT=BASE/"evidence"
FOLDER=HERE/"runs/windows357"
WINDOWS=(3,5,7)
IDS=keys("test")
MODES=["main4/base","main4/sft","main9/base","main9/sft","controls/random","controls/nearest","controls/repeat"]

def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def initialize():
    run_repeat()
    for tag in ["random","nearest"]:
        path=FOLDER/"controls"/tag
        for n in WINDOWS:
            evaluate(tag,{},path,tail=n)
    for k in ["ls20-c-04","ls20-c-05","ls20-official-l06"]:
        for n in WINDOWS:
            length=len(LEVELS[k]["path"])
            episode=Episode(k).prefix(length-n)
            board(f"{k}-tail{n}",episode.grid)
            print(k,"path length",length,"engine prefix",len(episode.history),"reference",
                  [action_text(x) for x in LEVELS[k]["path"][-n:]])

def read_records(tag,n):
    directory=FOLDER/tag
    report=directory/f"test-tail{n}.json"
    obj=read_json(report)
    assert [x["key"] for x in obj]==IDS and len(obj)==177
    if tag.startswith("main"):
        meta=read_json(directory/"metadata.json")
        assert meta["windows"][str(n)]["sha256"]==hashfile(report)
        assert meta["rules_sha256"]==hashfile(HERE/"runs"/tag/"manual.json")
        assert meta["stage"]==tag.split("/")[1]
        if tag.endswith("sft"):
            root=HERE/"runs"/tag.split("/")[0]
            selected=read_json(root/"selection.json")["epoch"]
            assert meta["adapter_sha256"]==hashfile(root/("epoch"+str(selected))/"adapter_model.safetensors")
    if n in (3,5) and tag!="controls/repeat":
        old=read_json(HERE/"runs"/tag/report.name)
        print("Repeat check",tag,n,"identical records",sum(x==y for x,y in zip(old,obj,strict=True)),flush=True)
        assert all((x["key"],x["status"])==(y["key"],y["status"]) for x,y in zip(old,obj,strict=True))
    for row in obj:
        ref=LEVELS[row["key"]]
        assert row["prefix"]==max(0,len(ref["path"])-n) and row["tail"]==n
        assert row["limit"]==min(n,ref["budget"]-row["prefix"])
        assert row["seed"]==4711
    return {r["key"]:r for r in obj}

def won(r):
    return int(r["status"]=="advance")

def comparison(base,trained,idx):
    plus=[k for k in idx if won(trained[k])>won(base[k])]
    minus=[k for k in idx if won(trained[k])<won(base[k])]
    x,y=[sum(won(data[k]) for k in idx) for data in (base,trained)]
    assert len(plus)-len(minus)==y-x
    result=dict(count=len(idx),base=x,sft=y,net=y-x,gained=plus,lost=minus)
    if idx==IDS:
        result.update(paired=paired([LEVELS[k]["game"] for k in idx],
                             [won(trained[k])-won(base[k]) for k in idx]))
    return result

def category(k,n):
    seq=LEVELS[k]["path"]
    return "shorter" if len(seq)<n else "identical" if len(set(seq[-n:]))==1 else "switched"

def compact(seq):
    return " ".join(action_text(x) for x in seq)

def main():
    out={}
    detail=[]
    checks={}
    tasks=[]
    for n in WINDOWS:
        policies={tag:read_records(tag,n) for tag in MODES}
        for tag,rows in policies.items():
            tasks.extend((v,True) for v in rows.values())
            checks[f"{n}/{tag}"]=dict(episodes=len(rows),steps=sum(len(x["steps"]) for x in rows.values()),
                                     won=sum(won(x) for x in rows.values()))
        subset=[k for k in IDS if len(LEVELS[k]["path"])>7]
        groups={"all":IDS,"common_long":subset,
                 "with_prefix":[k for k in IDS if len(LEVELS[k]["path"])>n],
                 "from_start":[k for k in IDS if len(LEVELS[k]["path"])<=n]}
        for src in ["official","custom"]:
            groups[src]=[k for k in IDS if LEVELS[k]["source"]==src]
        for cat in ["identical","switched","shorter"]:
            groups[cat]=[k for k in IDS if category(k,n)==cat]
        out[n]={}
        for size in ["4","9"]:
            a,b=(policies["main"+size+"/"+stage] for stage in ("base","sft"))
            result={name:comparison(a,b,idx) for name,idx in groups.items()}
            out[n][size]=result
            print("Summary",n,size,[(k,r["count"],r["base"],r["sft"]) for k,r in result.items()],flush=True)
        out[n]["controls"]={tag:sum(won(r) for r in policies["controls/"+tag].values()) for tag in ("random","nearest","repeat")}
        for key in IDS:
            seq=LEVELS[key]["path"]
            ref=policies["main4/base"][key]
            sample=dict(key=key,source=LEVELS[key]["source"],window=n,ref_len=len(seq),
                        prefix=ref["prefix"],limit=ref["limit"],end_type=category(key,n),
                        reference=compact(seq[-n:]),start_sha256=ref["start"])
            for tag,records in policies.items():
                r=records[key]
                assert (r["prefix"],r["limit"],r["start"])==(ref["prefix"],ref["limit"],ref["start"])
                label=tag.replace("/","_")
                sample[label+"_won"]=won(r)
                sample[label+"_moves"]=compact([x[0] for x in r["steps"]])
            detail.append(sample)
    with get_context("fork").Pool(5,maxtasksperchild=40) as pool:
        verified=list(pool.imap(verify_task,tasks,chunksize=5))
    assert sum(x[0] for x in verified)==sum(r["steps"] for r in checks.values())
    assert sum(x[1] for x in verified)==sum(r["won"] for r in checks.values())
    print("Replay passed",len(verified),"episodes",sum(x[0] for x in verified),"moves")
    for k in ["ls20-c-04","ls20-official-l06"]:
        for s in detail:
            if s["key"]==k: print("Example",k,s["window"],s["reference"],s["main4_base_moves"],s["main4_sft_moves"],s["main4_sft_won"])
    with (OUT/"windows357.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    (OUT/"windows357.json").write_text(json.dumps(dict(results=out,checks=checks),indent=2)+"\n")

if __name__=="__main__":
    if "--initialize" in sys.argv:initialize()
    else:main()
