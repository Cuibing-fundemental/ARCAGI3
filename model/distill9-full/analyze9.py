"""Compute paired level and game-family statistics from verified native rollouts."""
from collections import Counter
import argparse
from statistics import mean
import numpy as np
from common9 import keys, LEVELS, SEED, OUT, check, read_json, save, sha

def aggregate(rows):
    return dict(n=len(rows),mean=mean(r["points"] for r in rows),
        avg_k=mean(r["k"] for r in rows),positive=sum(r["k"]>0 for r in rows),
        full=sum(r["k"]==r["m"] for r in rows),k5=sum(r["k"]>=5 for r in rows),
        k10=sum(r["k"]>=10 for r in rows),k20=sum(r["k"]>=20 for r in rows),
        tested=sum(len(r["trace"]) for r in rows),observed_wins=sum(len(r["tested_wins"]) for r in rows))

def compare(first,second):
    assert [r["key"] for r in first]==[r["key"] for r in second]==keys("test")
    families=sorted(set(r["family"] for r in first))
    deltas=np.array([a["points"]-b["points"] for a,b in zip(first,second)])
    groups=np.array([families.index(r["family"]) for r in first])
    sums=np.bincount(groups,weights=deltas)
    sizes=np.bincount(groups)
    rng=np.random.default_rng(SEED)
    def interval(values):
        return np.quantile(values,[.025,.975]).tolist()
    selected=rng.integers(0,len(families),size=(20000,len(families)))
    families_ci=interval(sums[selected].sum(1)/sizes[selected].sum(1))
    indices=rng.integers(0,len(first),size=(20000,len(first)))
    independent_ci=interval(deltas[indices].mean(1))
    by_family={name:dict(n=int(sizes[i]),sum=float(sums[i]),delta=float(sums[i]/sizes[i]))
               for i,name in enumerate(families)}
    return dict(delta=float(deltas.mean()),better=int((deltas>0).sum()),worse=int((deltas<0).sum()),
                tied=int((deltas==0).sum()),family_ci=families_ci,level_ci=independent_ci,
                families=len(families),by_family=by_family)

def read_verified(folder):
    path=folder/"summary.json"
    verified=read_json(folder/"verified.json")
    assert verified["summary"]==sha(path) and verified["native"]
    return read_json(path)

def readold(arm):
    folder=OUT.parent.parent/"distill9"/"runs"/"eval"/arm/"test"
    return read_verified(folder)

def analyze(arms):
    check()
    result={}
    paired={}
    data={}
    for arm in arms:
        root=OUT/"eval"/arm/"test"
        obj=readold(arm[4:]) if arm.startswith("old-") else read_verified(root)
        rows=obj["records"]
        assert [r["key"] for r in rows]==keys("test")
        assert all(LEVELS[r["key"]]["game"]==r["family"] for r in rows)
        stats={"all":aggregate(rows),"driver":obj["driver"],"steps":obj["steps"]}
        for section in ("official","custom"):
            stats[section]=aggregate([r for r in rows if r["source"]==section])
        fixed=OUT/"fixed"/arm/"test"
        if (fixed/"verified.json").exists():
            stats["fixed"]=read_verified(fixed)["windows"]
        for name,other in data.items():
            paired[arm+" minus "+name]=compare(rows,other)
        result[arm]=stats
        data[arm]=rows
        print(arm,"mean",round(stats["all"]["mean"],4),"positive",stats["all"]["positive"],
              "full",stats["all"]["full"],flush=True)
    save(OUT/"comparison.json",dict(test=result,paired=paired,seed=SEED,bootstrap=20000))
    levels=[]
    for i,key in enumerate(keys("test")):
        levels.append(dict(key=key,game=LEVELS[key]["game"],source=LEVELS[key]["source"],
            m=len(LEVELS[key]["path"]),arms={arm:{k:r[i][k] for k in ("points","k","trace")} for arm,r in data.items()}))
    save(OUT/"levels.json",levels)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arms",nargs="+")
    analyze(parser.parse_args().arms)
