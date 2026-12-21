"""Scoring for the last-k handoff. No GPU, training code, or environment dependencies."""
from collections import Counter
from statistics import mean


def score(m,k):
    if type(m)!=int or type(k)!=int or m<1 or not 0<=k<=m:
        raise ValueError("Expected 0 <= k <= m and m >= 1")
    if m<=5:return 100*k/m
    if k<=5:return 10*k
    return 50+50*(k-5)/(m-5)


def level_summary(key,source,m,winners,complete=True):
    wins=sorted(set(winners))
    assert all(type(v)==int and 0<v<=m for v in wins)
    k=max(wins,default=0)
    contiguous=0
    for v in wins:
        if v!=contiguous+1:break
        contiguous+=1
    return dict(key=key,source=source,m=m,k=k,points=score(m,k),won=sorted(wins),
                contiguous=contiguous if complete else None,continuous_score=score(m,contiguous) if complete else None,
                nonmonotone=(int(len(wins)!=k) if complete else None),full=int(k==m))


def stats(rows):
    n=len(rows)
    assert n>0 and len(set(r["key"] for r in rows))==n
    return dict(n=n,mean=mean(r["points"] for r in rows),avg_k=mean(r["k"] for r in rows),
                full=sum(r["full"] for r in rows),positive=sum(r["k"]>0 for r in rows),
                fifty=sum(r["points"]>=50 for r in rows),k5=sum(r["k"]>=5 for r in rows),
                starts=sum(r["m"] for r in rows),successful_starts=sum(len(r["won"]) for r in rows),
                nonmonotone=sum(r["nonmonotone"] for r in rows) if all(r["nonmonotone"] is not None for r in rows) else None,
                continuous_mean=mean(r["continuous_score"] for r in rows) if all(r["continuous_score"] is not None for r in rows) else None,
                histogram={str(k):v for k,v in sorted(Counter(r["k"] for r in rows).items())})


def aggregate(rows):
    return {src:stats([r for r in rows if src=="all" or r["source"]==src])
            for src in ("all","official","custom") if src=="all" or any(r["source"]==src for r in rows)}
