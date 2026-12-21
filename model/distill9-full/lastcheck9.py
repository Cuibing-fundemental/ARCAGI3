"""Independent local check of the final-step intervention and its exact continuation prefixes."""
from collections import Counter
import statistics
import numpy as np
from common9 import OUT, HOME, LEVELS, SEED, sha, read_json, save, keys, check
from analyze9 import read_verified
from reach4_core import load

def earlier(arm):
    folder=OUT/"eval"/arm/"test"
    result=read_verified(folder)
    assert result["rollouts"]==sha(folder/"rollouts.json.gz")
    rollouts=load(folder/"rollouts.json.gz")["trials"]
    data=[t for t in rollouts if t["k"]==1]
    gen=load(folder/"generations.json.gz")
    assert result["generations"]==sha(folder/"generations.json.gz")
    return folder,data,gen

def extra(cap,base):
    folder=OUT/"fixed"/f"cot-extend{cap}"/"test"
    result=read_verified(folder)
    cfg=read_json(folder/"protocol.json")
    assert cfg["extension"]==sha(HOME/"extend9.py")
    assert cfg["anchor"]==sha(base/"protocol.json")
    assert cfg["adapter"]==read_json(base/"protocol.json")["adapter"]
    assert result["generations"]==sha(folder/"generations.json.gz")
    traces=load(folder/"generations.json.gz")
    trials=load(folder/"rollouts1.json.gz")
    assert len(traces)==len(trials)==177
    assert result["driver"]["closed"]==sum(int(closed) for closed,tokens in traces.values())
    assert result["driver"]["reasoning_tokens"]==sum(len(ids) for closed,ids in traces.values())
    return trials,traces

def comparison(a,b):
    assert [r["key"] for r in a]==[r["key"] for r in b]==keys("test")
    wins_a=np.array([int(t["status"]=="advance") for t in a])
    wins_b=np.array([int(t["status"]=="advance") for t in b])
    fam=np.array([LEVELS[t["key"]]["game"] for t in a])
    names=sorted(set(fam))
    differences=wins_b-wins_a
    sizes=np.array([(fam==n).sum() for n in names])
    sums=np.array([differences[fam==n].sum() for n in names])
    sample=np.random.default_rng(SEED).integers(0,len(names),size=(20000,len(names)))
    ci=np.quantile(sums[sample].sum(1)/sizes[sample].sum(1),[.025,.975])
    return dict(delta=float(np.mean(differences)),ci=ci.tolist(),gained=int((differences>0).sum()),
                lost=int((differences<0).sum()),same_prompt=sum(x["events"][0][3]==y["events"][0][3] for x,y in zip(a,b)))

def main():
    check()
    base,results,gen=earlier("cot-think8192")
    _,direct,_=earlier("cot-think0")
    out={}
    prev=gen
    prev_trials=results
    for cap in (8192,16384,32768):
        trials,traces=(results,gen) if cap==8192 else extra(cap,base)
        summary=Counter()
        lengths=[]
        for a,b in zip(prev_trials,trials,strict=True):
            assert a["key"]==b["key"]
            x,y=a["events"][0],b["events"][0]
            assert x[3]==y[3] and x[4]==y[4]
            old,first=prev[x[3]]
            complete,tokens=traces[y[3]]
            assert tokens[:len(first)]==first
            assert len(tokens)<=cap
            if old:assert complete and tokens==first and x==y
            if complete:assert len(tokens)<cap
            lengths.append(len(tokens))
            ok=int(b["status"]=="advance")
            summary["wins"]+=ok
            t="natural" if complete else "forced"
            summary[t]+=1
            summary[t+"_wins"]+=ok
            summary["changed_action"]+=int(x[0]!=y[0])
            tail=tokens[-1024:]
            if len(tail)>7:
                div=len(set(zip(*(tail[i:] for i in range(8)))))/(len(tail)-7)
                summary[t+"_low_diversity_tail"]+=int(div<.5)
        out[cap]=dict(summary,n=len(trials),median=statistics.median(lengths),mean=statistics.mean(lengths),
                      over_initial=comparison(results,trials),over_direct=comparison(direct,trials))
        print("Final step",cap,out[cap])
        prev,prev_trials=traces,trials
    save(OUT/"continuation-audit.json",out)

if __name__=="__main__":
    main()
