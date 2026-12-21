"""Verify SFT targets, selected LoRA weights and reward-bearing native rollouts without torch."""
from collections import Counter,defaultdict
from math import log,exp,isfinite,isclose,sqrt
from multiprocessing import get_context
from random import Random
from pathlib import Path
import numpy as np
from reach4_core import *
from reach4_learning import (TRAIN,REPLICAS,TEMPERATURE,RULE_TEMP,demonstrations,score,
                             from_start,curriculum,MAX_K)
from reach4_verify import OUT
from weights import read as tensors


def adapter(stage):
    directory=TRAIN/stage
    original=weight("sft" if stage=="tuned" else "tuned")/"adapter_model.safetensors"
    final=weight(stage)/"adapter_model.safetensors"
    protocol=read_json(directory/"protocol.json")
    assert protocol["start"]==sha(original) and protocol["size"]=="4B"
    assert protocol["train"]==keys("train") and protocol["development"]==keys("dev")
    assert protocol["scripts"]==proof()|source_signature(("reach4_learning","reach4_train"))
    selected=read_json(directory/"selection.json")
    table=selected["candidates"]
    for r in table:
        data=read_json(directory/r["tag"]/"development.json")
        assert set(data["best"])==set(keys("dev")) and len(data["outcomes"])==MAX_K
        best=Counter()
        wins=0
        for k,group in enumerate(data["outcomes"],1):
            assert set(group)=={key for key in keys("dev") if len(LEVELS[key]["path"])>=k}
            for name,(status,steps,t) in group.items():
                assert 0<steps<=k
                if status=="advance":
                    best[name]=k
                    wins+=1
        assert all(best[x]==k for x,k in data["best"].items())
        avg=sum(score(len(LEVELS[x]["path"]),best[x]) for x in keys("dev"))/len(keys("dev"))
        n_full=sum(best[x]==len(LEVELS[x]["path"]) for x in keys("dev"))
        assert r["validation"]==[avg,wins,n_full]
    idx=max(range(len(table)),key=lambda i:(table[i]["validation"],-i))
    assert selected["choice"]==idx and table[idx]["sha256"]==sha(final)==selected["sha256"]
    a,b=tensors(original),tensors(final)
    assert a.keys()==b.keys()
    num=sum(t.size for t in a.values())
    assert num==10469376
    changed=sum(not np.array_equal(x,b[k]) for k,x in a.items())
    before=sum(float(np.dot(x,x)) for x in a.values())
    delta=sum(float(np.dot(x-b[k],x-b[k])) for k,x in a.items())
    assert delta>0 and changed>0
    return dict(trainable=num,arrays=len(a),changed=changed,delta=sqrt(delta/before),selection=selected)


def check_sft():
    samples,stats=demonstrations()
    directory=TRAIN/"tuned"
    assert samples==load(directory/"examples.json.gz")
    logbook=read_json(directory/"log.json")
    assert all(isfinite(row["norm"]) and isfinite(row["loss"]) for row in logbook)
    for epoch in (1,2):
        assert sorted(i for r in logbook if r["epoch"]==epoch for i in r["samples"])==list(range(len(samples)))
    result=dict(stats=stats,steps=len(logbook),adapter=adapter("tuned"),
                log=sha(directory/"log.json"),samples=sha(directory/"examples.json.gz"))
    print("SFT verified",stats,len(logbook),result["adapter"]["selection"]["tag"],flush=True)
    return result


def draw(logits,penalty,temp,rng):
    values=[(v-c)/temp for v,c in zip(logits,penalty,strict=True)]
    top=max(values)
    point=[x-top for x in values]
    take=max(range(len(point)),key=lambda i:point[i]-log(-log(max(rng.random(),1e-18))))
    return take,point[take]-log(sum(exp(x) for x in point))


def episode(trace):
    name,k=trace["key"],trace["k"]
    assert LEVELS[name]["split"]=="train" and 1<=k<=min(len(LEVELS[name]["path"]),MAX_K)
    actor=from_start(name,k)
    assert digest(actor.e.grid)==trace["initial"]
    rng=Random(trace["seed"])
    for a,text,qsha,asha,rchoice,rr,mr,rlp,alp,after in trace["events"]:
        q=actor.ask()
        assert sha_text(q.rule_prompt)==qsha and len(rr)==len(q.rules)
        ri,rvalue=draw(rr,[0.]*len(rr),RULE_TEMP,rng)
        assert ri==rchoice and text==q.rules[ri] and isclose(rlp,rvalue,abs_tol=1e-8)
        assert sha_text(q.decision(ri))==asha
        ai,avalue=draw(mr,q.penalty,TEMPERATURE,rng)
        assert len(mr)==len(q.options) and isclose(avalue,alp,abs_tol=1e-8)
        assert list(q.options.values())[ai]==a
        actor.play(a)
        assert digest(actor.e.grid)==after
    assert 1<=len(trace["events"])<=k
    status=actor.e.status
    if status=="running":
        assert len(trace["events"])==k
        status="cutoff"
    assert status==trace["status"]
    return len(trace["events"])


def check_rl(workers):
    folder=TRAIN/"rl"
    ledger=read_json(folder/"log.json")
    plan=curriculum()
    assert len(ledger)==len(plan)==224
    totals=defaultdict(Counter)
    best=Counter()
    all_episodes=[]
    signature=hashlib.sha256()
    for i,((k,names),event) in enumerate(zip(plan,ledger,strict=True),1):
        path=folder/"rollouts"/f"{i:03}.json.gz"
        signature.update(path.read_bytes())
        batch=load(path)
        stats=totals[k]
        assert k==event["k"] and i==event["index"] and names==event["names"]
        assert len(batch["traces"])==REPLICAS*len(names)==event["episodes"]
        assert sum(len(r["events"]) for r in batch["traces"])==event["actions"]
        won=mixed=0
        for j,(name,data) in enumerate(zip(names,batch["groups"],strict=True)):
            assert best[name]==data["prior"] and data["key"]==name and data["k"]==k
            m=len(LEVELS[name]["path"])
            gap=(score(m,k)-score(m,best[name]))/10
            assert isclose(data["extra"],gap)
            subset=batch["traces"][REPLICAS*j:REPLICAS*(j+1)]
            wins=[]
            for rep,r in enumerate(subset):
                assert r["key"]==name and r["seed"]==SEED+i*10000+j*100+rep and r["k"]==k
                wins.append(int(r["status"]=="advance"))
            assert sum(wins)==data["wins"]
            for n,value in enumerate(data["advantages"]):
                other=[v for t,v in enumerate(wins) if t!=n]
                assert isclose(value,gap*(wins[n]-sum(other)/len(other)),abs_tol=1.e-9)
            assert abs(sum(data["advantages"]))<1.e-8
            if any(wins):best[name]=k
            won+=sum(wins)
            mixed+=int(0<sum(wins)<len(wins))
        assert event["wins"]==won and event["mixed"]==mixed
        assert all(isfinite(event[v]) for v in ("norm","drift","loss"))
        if not mixed:assert event["norm"]==0.
        stats.update(groups=len(names),trials=event["episodes"],steps=event["actions"],mixed=mixed,
                     successes=won,updates=int(event["norm"]>0.),batches=1)
        all_episodes.extend(batch["traces"])
    assert len(all_episodes)==10464
    count=0
    with get_context("fork").Pool(workers,maxtasksperchild=60) as pool:
        for i,n in enumerate(pool.imap_unordered(episode,all_episodes,chunksize=12),1):
            count+=n
            if i%1200==0:print("Replayed RL",i,len(all_episodes),flush=True)
    total=sum(totals.values(),Counter())
    assert count==total["steps"] and total["updates"]>0
    result=dict(total=dict(total),windows={str(k):dict(d) for k,d in totals.items()},
                rollouts=signature.hexdigest(),log=sha(folder/"log.json"),adapter=adapter("rl"))
    print("RL verified",dict(total),result["adapter"]["selection"]["tag"],flush=True)
    return result


if __name__=="__main__":
    sft=check_sft()
    rl=check_rl(4)
    save(OUT/"checked/training.json",dict(sft=sft,rl=rl,verifier=sha(Path(__file__))))
