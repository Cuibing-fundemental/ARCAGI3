"""Recheck each dose of the extra rule reward against the originally sampled history."""
from collections import Counter
from math import isfinite,isclose
from multiprocessing import get_context
from pathlib import Path
from random import Random
from statistics import mean
import argparse
import reach4_check_train as verify
from reach4_core import (load,read_json,save,LEVELS,sha,SEED,digest)
from reach4_bonus import (ARM,MAXIMUM,COEFFICIENT,DEST,TRAIN,checkpoint_path,setup,extra_protocol,
                          REPLICAS,from_start,original_weight,auxiliary)
from reach4_history import sha_text
from reach4_verify import OUT
from reach4_metric import score
from last_reward import parse,condition,effects,independent_counts


def independent(row):
    t,preflight=row
    key=t["key"]
    assert LEVELS[key]["split"]=="train"
    native=from_start(key,t["k"])
    rng=Random(t["seed"])
    assert digest(native.e.grid)==t["initial"]
    support=[]
    bank=independent_counts(key,"train")
    for a,text,rh,ah,i,rs,ascores,lp1,lp2,frame in t["events"]:
        q=native.ask()
        idx,v=verify.draw(rs,[0.]*len(rs),verify.RULE_TEMP,rng)
        assert idx==i and text==q.rules[i] and isclose(v,lp1,abs_tol=1e-8)
        assert sha_text(q.rule_prompt)==rh and sha_text(q.decision(i))==ah
        pred,av=verify.draw(ascores,q.penalty,verify.TEMPERATURE,rng)
        assert list(q.options.values())[pred]==a and isclose(av,lp2,abs_tol=1e-8)
        spec=parse(text)
        value=0.
        if spec:
            tag,color,kind=spec
            prev=native.e.frames
            hits=[(color,kind) in effects(prev[j].tobytes(),prev[j+1].tobytes()) for j,move in
                  enumerate(native.e.history) if condition(prev[j],move)==tag]
            assert hits and any(hits)
            if bank[tag]>=2:value=mean(hits)*bank[spec]/bank[tag]
        support.append(value)
        native.play(a)
        assert digest(native.e.grid)==frame
    assert len(support)<=t["k"]
    status=native.e.status
    if status=="running":
        assert len(support)==t["k"]
        status="cutoff"
    assert t["status"]==status
    if preflight:
        assert all(abs(left-right)<1e-10 for left,right in zip(support,auxiliary(t),strict=True))
    return support


def inspect(workers,control=False):
    folder=TRAIN/"rl" if control else DEST
    book=read_json(folder/"log.json")
    schedule=setup()
    if not control:
        assert len(book)==len(schedule)
        assert read_json(DEST/"reward.json")==extra_protocol()
        assert read_json(DEST/"protocol.json")==dict(read_json(TRAIN/"rl/protocol.json"),stage=ARM)
    totals=Counter()
    by_step={}
    history=Counter()
    cases=[]
    originals=[]
    for i,(k,names) in enumerate(schedule,1):
        batch=load(folder/"rollouts"/f"{i:03}.json.gz")
        original=load(TRAIN/"rl/rollouts"/f"{i:03}.json.gz")
        traces=batch["traces"]
        assert len(traces)==REPLICAS*len(names)
        assert all(x["key"]==y["key"] and x["seed"]==y["seed"] and x["initial"]==y["initial"]
                   and x["k"]==y["k"]==k for x,y in zip(traces,original["traces"],strict=True))
        if i==1:identical=traces==original["traces"]
        originals.append(batch)
        cases.extend((t,control) for t in traces)
    assert len(cases)==2760
    with get_context("fork").Pool(workers,maxtasksperchild=52) as pool:
        all_signals=iter(pool.map(independent,cases,chunksize=10))
    matched=[]
    for i,((k,names),batch) in enumerate(zip(schedule,originals,strict=True),1):
        log=book[i-1]
        assert (log["k"],log["index"],log["names"])==(k,i,names)
        assert all(isfinite(log[v]) for v in ("norm","loss","drift"))
        stats=Counter()
        for j,(name,data) in enumerate(zip(names,batch["groups"],strict=True)):
            assert (name,k,history[name])==(data["key"],data["k"],data["prior"])
            m=len(LEVELS[name]["path"])
            gain=(score(m,k)-score(m,history[name]))/10
            assert isclose(gain,data["extra"])
            wins=[]
            signals=[]
            for rep in range(REPLICAS):
                index=j*REPLICAS+rep
                t=batch["traces"][index]
                assert t["seed"]==SEED+i*10000+j*100+rep and t["key"]==name
                wins.append(int(t["status"]=="advance"))
                values=next(all_signals)
                if not control:
                    assert all(abs(v-z)<1e-9 for v,z in zip(values,batch["signals"][index],strict=True))
                signals.append(mean(values))
                stats["actions"]+=len(values)
            if any(wins):history[name]=k
            assert data["wins"]==sum(wins)
            task=[gain*w for w in wins]
            bonuses=[COEFFICIENT*s for s in signals]
            if not control:assert all(abs(x-y)<1e-9 for x,y in zip(signals,data["support"],strict=True))
            rewards=[r+(0 if control else extra) for r,extra in zip(task,bonuses,strict=True)]
            for p,z in enumerate(rewards):
                residual=z-mean(rewards[:p]+rewards[p+1:])
                assert abs(residual-data["advantages"][p])<1.e-8
                if not control:
                    assert abs(task[p]-mean(task[:p]+task[p+1:])-data["task_advantages"][p])<1e-8
                    assert abs(bonuses[p]-mean(bonuses[:p]+bonuses[p+1:])-data["rule_advantages"][p])<1e-8
            varied=max(signals)-min(signals)>1e-10
            active=max(rewards)-min(rewards)>1e-10
            mixed=0<sum(wins)<REPLICAS
            stats.update(groups=1,episodes=len(rewards),wins=sum(wins),mixed=int(mixed),active=int(active),
                support_varied=int(varied),only_rule=int(active and not mixed),all_failed_active=int(active and not any(wins)))
            matched.append(dict(key=name,k=k,prior=data["prior"],extra=gain,wins=wins,support=signals,
                                advantages=data["advantages"]))
        for tag in ("episodes","wins","mixed","actions"):assert stats[tag]==log[tag]
        if not control:assert stats["support_varied"]==log["varied"]
        stats.update(batches=1,updates=int(log["norm"]>0))
        by_step.setdefault(str(k),Counter()).update(stats)
        totals.update(stats)
    assert totals["episodes"]==2760 and totals["groups"]==460 and totals["batches"]==59
    if control:
        assert totals["updates"]==58
        print("Original first two windows",dict(totals))
        return
    assert verify.weight is original_weight
    verify.weight=checkpoint_path
    adapter=verify.adapter(ARM)
    assert adapter["selection"]["tag"]=="through-2" and len(adapter["selection"]["candidates"])==1
    save(OUT/"checked/bonus-training.json",dict(protocol=extra_protocol(),counts=dict(totals),
        windows=by_step,groups=matched,identical_first_batch=identical,verifier=sha(Path(__file__)),
        log=sha(folder/"log.json"),adapter=adapter))
    print("Verified extra reward",dict(totals),"first batch",identical,"validation",adapter["selection"]["candidates"][0]["validation"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("preflight","train","early","full"))
    p.add_argument("--workers",type=int,default=4)
    cfg=p.parse_args()
    if cfg.mode in ("train","preflight"):inspect(cfg.workers,cfg.mode=="preflight")
    elif cfg.mode=="early":
        import reach4_prefix as checks
        assert checks.weight is original_weight
        checks.weight=checkpoint_path
        checks.check(ARM,10,cfg.workers)
    else:
        import reach4_native as native
        import reach4_verify as checks
        assert checks.weight is original_weight
        checks.weight=checkpoint_path
        checks.verify(ARM,"test",cfg.workers,False)
        native.audit(ARM,cfg.workers)


if __name__=="__main__":main()
