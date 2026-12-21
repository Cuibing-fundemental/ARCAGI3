"""Replay all archived actions independently and test baseline information barriers."""
from world import DS, HERE, LEVELS, Episode, save, read_json, group, digest, keys
from perception import build, gridmask, candidate
from collections import Counter
import argparse, json, hashlib, multiprocessing as mp, time

def verify_task(job):
    rec,options=job
    key=rec["key"]
    assert 0<=rec["prefix"] and rec["steps"] and rec["limit"]>0
    if rec["tail"]==0: assert rec["prefix"]==0
    else: assert rec["prefix"]==max(0,len(LEVELS[key]["path"])-rec["tail"])
    e=Episode(key).prefix(rec["prefix"])
    assert rec["limit"]==min(e.budget-rec["prefix"],rec["tail"] or e.budget)
    assert rec["start"]==digest(e.grid)
    assert len(rec["steps"])<=rec["limit"]
    for a,h,b,changed in rec["steps"]:
        if options:
            r=build(key,e.frames,e.history,e.legal())
            assert a in r["options"].values() and b in r["options"].values(),(key,len(e.history),a,b)
        before=gridmask(e.grid)
        e.play(a)
        assert digest(e.grid)==h,(key,len(e.history))
        assert (before!=gridmask(e.grid))==bool(changed)
    assert e.status==rec["status"] or (e.status=="running" and rec["status"]=="cutoff" and len(rec["steps"])==rec["limit"])
    return len(rec["steps"]),rec["status"]=="advance"

def verify_folder(path,workers,options):
    results={}
    files=[p for p in path.glob("*.json") if p.name.endswith(("-full.json","-tail1.json","-tail3.json","-tail5.json","-easy.json","no-rule.json"))]
    for p in sorted(files):
        rows=read_json(p)
        ids=[r["key"] for r in rows]
        assert len(set(ids))==len(ids)
        if p.name.startswith("test") or p.name=="no-rule.json":
            assert set(ids)==set(keys("test"))
        if p.name.endswith("-full.json"): assert all(r["tail"]==0 for r in rows)
        with mp.get_context("fork").Pool(workers,maxtasksperchild=10) as pool:
            out=pool.map(verify_task,[(r,options) for r in rows],chunksize=2)
        results[p.name]=dict(count=len(rows),moves=sum(o[0] for o in out),successes=sum(o[1] for o in out),
               candidates=options,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        print("Verified",path.name,p.name,results[p.name],flush=True)
    assert results
    save(path/"verified.json",results)

def oracle(job):
    key,pairs=job
    e=Episode(key)
    reason="solved"
    for row,lab in pairs:
        assert e.status=="running" and row["t"]==len(e.history)
        if not lab["same"]:
            reason="missing"
            break
        # Follow an observable-equivalent candidate from the archived reference path.
        chosen=row["label"] if row["label"] in lab["same"] else lab["same"][0]
        action=row["options"][chosen]
        if action not in build(key,e.frames,e.history,e.legal())["options"].values():
            reason="history"
            break
        e.play(action)
        if e.status=="advance": break
        if digest(e.grid)!=lab["after"] or e.status!="running":
            reason="hidden"
            break
    return dict(key=key,reason=reason,won=e.status=="advance",steps=len(e.history),reference=len(pairs),
                unsupported=sum(not lab["same"] for row,lab in pairs))

def audit_split():
    actions=read_json(DS/"actions_test.json")
    labs=read_json(DS/"labels_test.json")
    data={}
    for r,m in zip(actions,labs,strict=True):
        assert (r["key"],r["t"])==(m["key"],m["t"])
        data.setdefault(r["key"],[]).append((r,m))
    with mp.get_context("fork").Pool(5,maxtasksperchild=8) as pool:
        results=pool.map(oracle,data.items(),chunksize=1)
    save(DS/"oracle.json",results)
    for source in ("official","custom"):
        rows=[r for r in results if LEVELS[r["key"]]["source"]==source]
        print(source,"oracle trace",Counter(r["reason"] for r in rows),"won",sum(r["won"] for r in rows))
    for split in ("train","dev","test"):
        rows=read_json(DS/f"actions_{split}.json")
        labels=read_json(DS/f"labels_{split}.json")
        assert all(LEVELS[r["key"]]["split"]==split for r in rows)
        assert len(rows)==len(labels)
        assert all(r["label"] in s["same"] for r,s in zip(rows,labels) if r["action"]<4096)
        print(split,"available",sum(bool(s["same"]) for s in labels),len(rows))
    manuals=read_json(DS/"manuals.json")
    training=read_json(DS/"rule_train.json")
    assert not {r["question"] for r in training}&{p["question"] for v in manuals.values() for p in v}
    for r in training+sum(manuals.values(),[]):
        assert r["y"]//2==max(range(3),key=lambda j:abs(r["margins"][j]))
        assert r["y"]%2==(r["margins"][r["y"]//2]<0)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="*")
    p.add_argument("--split",action="store_true")
    p.add_argument("--options",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if args.split: audit_split()
    for path in args.paths:
        verify_folder(HERE/path,args.workers,args.options)
