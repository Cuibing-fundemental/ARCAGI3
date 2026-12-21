"""Conservative suffix cycle audit, without decoding any reasoning text."""
from collections import Counter
from statistics import median
from common9 import OUT, read_json, sha, save
from analyze9 import read_verified
from reach4_core import load

def cycle(tokens):
    # Require at least 1024 consecutive exact agreements with a shifted copy.
    if len(tokens)<1536:return 0,0
    tail=tokens[-1024:]
    for p in range(1,513):
        if tokens[-1024-p:-p]!=tail:continue
        start=len(tokens)-1024-p
        while start>0 and tokens[start-1]==tokens[start+p-1]:start-=1
        return p,len(tokens)-start
    return 0,0

def inspect(folder,first):
    data=read_verified(folder)
    path=folder/"generations.json.gz"
    assert data["generations"]==sha(path)
    rows=load(path)
    if "windows" in data:
        trials=load(folder/"rollouts1.json.gz")
    else:
        trials=load(folder/"rollouts.json.gz")["trials"]
    initial={t["events"][0][3]:t["status"]=="advance" for t in trials if t["k"]==1}
    assert len(initial)==177
    selected=list(initial) if first else list(rows)
    counts=Counter()
    periods=[]
    lengths=[]
    for tag in selected:
        closed,tokens=rows[tag]
        counts["total"]+=1
        counts["closed" if closed else "forced"]+=1
        p,n=cycle(tokens)
        if p:
            periods.append(p)
            lengths.append(n)
            counts["cycles"]+=1
            counts["cycle_closed" if closed else "cycle_forced"]+=1
        if first:
            counts["wins"]+=int(initial[tag])
            counts["wins_cycle" if p else "wins_other"]+=int(initial[tag])
    return dict(counts)|dict(common=Counter(periods).most_common(5),
                             median_period=median(periods) if periods else None,
                             median_span=median(lengths) if lengths else None)

def main():
    out={}
    for arm in ("short-think8192","cot-think2048","cot-think8192","cot-extend16384","cot-extend32768"):
        fixed="extend" in arm
        folder=OUT/("fixed" if fixed else "eval")/arm/"test"
        if not (folder/"verified.json").is_file():continue
        out[arm]={"last":inspect(folder,True)}
        if not fixed:out[arm]["all"]=inspect(folder,False)
        print("Cycle check",arm,[(k,r.get("cycle_forced",0),r.get("forced",0),r.get("median_span")) for k,r in out[arm].items()])
    save(OUT/"cycles.json",out)

if __name__=="__main__":
    main()
