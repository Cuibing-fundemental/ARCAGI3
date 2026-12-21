"""Offline labels only. Branches run in isolated processes on the same prefix."""
import os, sys, json, multiprocessing as mp
from collections import defaultdict
from world import LEVELS, DS, Episode, digest, save, read_json, step

def isolated(e,a):
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        os.close(rd)
        try:
            g,status=step(e.engine,a,e.source,e.index)
            os.write(wr,(digest(g)+" "+status).encode())
            os._exit(0)
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
    os.close(wr)
    raw=os.read(rd,1024)
    os.close(rd)
    _,code=os.waitpid(pid,0)
    if code: raise RuntimeError((e.key,len(e.history),a))
    return tuple(raw.decode().split())

def label_job(task):
    key,rows=task
    e=Episode(key)
    labels=[]
    for r in rows:
        t=r["t"]
        a=r["action"]
        assert t==len(e.history) and a==LEVELS[key]["path"][t]
        branches={}
        for c,z in r["options"].items():
            if z!=a and (r["last"] or (z>=4096 and a>=4096)):
                branches[c]=isolated(e,z)
        e.play(a)
        actual=digest(e.grid),e.status
        if not r["last"]:
            assert e.status=="running" and actual[0]==MANIFEST[key]["frames"][t+1]
        else:
            assert e.status=="advance"
        same=[c for c,z in r["options"].items() if z==a or
            (c in branches and (branches[c]==actual or (r["last"] and branches[c][1]=="advance")))]
        labels.append(dict(key=key,t=t,same=same,checked=len(branches),after=actual[0],
            nochange=[c for c,b in branches.items() if b[0]==MANIFEST[key]["frames"][t] and b[1]=="running"]))
    return labels

def main(split):
    global MANIFEST
    MANIFEST=read_json(DS/"manifest.json")
    raw=read_json(DS/f"actions_{split}.json")
    groups=defaultdict(list)
    for r in raw:
        groups[r["key"]].append(r)
    with mp.get_context("fork").Pool(4,maxtasksperchild=6) as pool:
        labels=[]
        for j,rows in enumerate(pool.imap(label_job,groups.items())):
            labels.extend(rows)
            if j%20==0: print(split,j,len(groups),sum(m["checked"] for m in labels),flush=True)
    assert all((p["key"],p["t"])==(q["key"],q["t"]) for p,q in zip(raw,labels,strict=True))
    save(DS/f"labels_{split}.json",labels)
    for kind in ("custom","official"):
        cases=[(r,m) for r,m in zip(raw,labels) if r["action"]>=4096 and LEVELS[r["key"]]["source"]==kind]
        print(split,kind,"clicks",len(cases),"represented",sum(bool(m["same"]) for r,m in cases),
              "nearest",sum(r["label"] in m["same"] for r,m in cases),"branches",sum(m["checked"] for r,m in cases),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:] or ["train","dev","test"]:
        main(s)
