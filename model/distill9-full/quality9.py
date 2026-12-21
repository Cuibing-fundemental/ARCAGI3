"""Describe teacher coverage and selection effects without exposing generated text."""
from collections import Counter
import hashlib
import json
from statistics import mean,median
from teacher9 import OUT, cached, classify
from common9 import LEVELS, SEED, sha
import numpy as np

def quality(rows):
    matches=[r for r,d,c in rows if c=="accepted"]
    tokens=[d["completion_tokens"] for r,d,c in rows if c=="accepted"]
    return dict(n=len(rows),levels=len({r["key"] for r,d,c in rows}),accepted=len(matches),
                accepted_levels=len({r["key"] for r in matches}),rate=len(matches)/len(rows) if rows else None,
                output_mean=mean(tokens) if tokens else None,output_median=median(tokens) if tokens else None,
                output_gt512=sum(n>512 for n in tokens),output_gt1024=sum(n>1024 for n in tokens),
                output_max=max(tokens,default=None),output_total=sum(tokens),
                output_gt8192=sum(n>8192 for n in tokens),output_gt32768=sum(n>32768 for n in tokens),
                counts=dict(Counter(c for r,d,c in rows)))

def matched(rows,previous):
    used={k for k,v in previous.items()}
    n=len(rows)
    movement=Counter()
    strata={}
    for r,d,c in rows:
        key=r["key"],r["t"]
        mark="both" if c=="accepted" and key in used else ("old_only" if key in used else "new_only" if c=="accepted" else "neither")
        movement[mark]+=1
        f=LEVELS[r["key"]]["game"]
        delta=int(c=="accepted")-int(key in used)
        if f not in strata:strata[f]=[0,0]
        strata[f][0]+=delta
        strata[f][1]+=1
    values=np.array([strata[f] for f in sorted(strata)])
    sample=np.random.default_rng(SEED).integers(0,len(strata),size=(20000,len(strata)))
    totals=values[sample].sum(axis=1)
    interval=np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist()
    new=movement["both"]+movement["new_only"]
    old=movement["both"]+movement["old_only"]
    return dict(n=n,old=old,new=new,difference=(new-old)/n,families=len(strata),family_ci=interval,
                counts=dict(movement))

def main():
    data=json.loads((OUT/"suffix.json").read_text())
    assert len(data)==2303
    from freeze9 import selection
    allowed=selection()
    data=[r for r in data if (r['key'],r['t']) in allowed]
    assert len(data)==463
    collection=[]
    for row in data:
        d=cached(row)
        collection.append((row,d,classify(row,d)))
    results={"all":quality(collection)}
    for name,f in [("source",lambda r:r["source"]),("switch",lambda r:str(r["switch"])),
                   ("depth",lambda r:str(r["k"])),("family",lambda r:r["key"].split("-")[0])]:
        groups=sorted({f(r) for r in data})
        results[name]={g:quality([v for v in collection if f(v[0])==g]) for g in groups}
    old=OUT.parent.parent/"distill9"/"runs"
    assert sha(OUT/"suffix.json")==sha(old/"suffix.json")
    previous={(r["key"],r["t"]):r["answer"] for r in json.loads((old/"verified.json").read_text())}
    assert len(previous)==930
    results["overlap"]={k:matched([v for v in collection if f(v[0])],previous) for k,f in [
        ("all",lambda r:True),("last",lambda r:r["k"]==1),("last_five",lambda r:r["k"]<=5),
        ("switch",lambda r:r["switch"]),("repeat",lambda r:r["t"]>0 and not r["switch"]),
        ("official",lambda r:r["source"]=="official"),("custom",lambda r:r["source"]=="custom")]}
    results["digest"]=hashlib.sha256((OUT/"verified.json").read_bytes()).hexdigest()
    (OUT/"quality.json").write_text(json.dumps(results,indent=2))
    print("Main set",results["all"])
    print("Matched",results["overlap"]["all"])

if __name__=="__main__":
    main()
