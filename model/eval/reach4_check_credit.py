"""Independently replay the first-action reward, its training samples, and the chosen adapter."""
from collections import Counter,defaultdict
import argparse
import math
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
import numpy as np
from reach4_core import ROOT,HERE,keys,load,read_json,save,sha,SEED,LEVELS,digest
from reach4_check_train import episode,tensors
from reach4_metric import score
from reach4_verify import OUT
from reach4_credit import (ARM,TRAIN,DEST,STRENGTH,checkpoint_path,original_weight,
                           advantages,comparison,definition)
from world import Episode


def complete(t):
    name=t["key"]
    path=LEVELS[name]["path"]
    pivot=len(path)-t["k"]
    actor=Episode(name)
    for i,move in enumerate(path):
        if i==pivot:
            assert digest(actor.grid)==t["initial"]
            move=t["events"][0][0]
        code=move if move<4096 else 6
        if code not in actor.legal():return 0
        actor.play(move)
        if i==pivot:assert digest(actor.grid)==t["events"][0][-1]
        if actor.status!="running":break
    return int(actor.status=="advance")


def verify_group(job):
    t,probe=job
    n=episode(t)
    return n,complete(t) if probe else None


def near(a,b):
    assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8),(a,b)


def confirm_adapter():
    selected=read_json(DEST/"selection.json")
    table=selected["candidates"]
    assert [r["tag"] for r in table]==["through-5","through-10"]
    choice=max(range(2),key=lambda j:(table[j]["validation"],-j))
    assert selected["choice"]==choice
    for entry in table:
        dev=read_json(DEST/entry["tag"]/"development.json")
        assert len(dev["outcomes"])==10
        solved=Counter()
        hits=0
        for k,level in enumerate(dev["outcomes"],1):
            assert set(level)=={x for x in keys("dev") if len(LEVELS[x]["path"])>=k}
            for x,(end,n,t) in level.items():
                assert 0<n<=k
                if end=="advance":
                    hits+=1
                    solved[x]=k
        first=mean(score(len(LEVELS[x]["path"]),solved[x]) for x in keys("dev"))
        full=sum(solved[x]==len(LEVELS[x]["path"]) for x in keys("dev"))
        near(first,entry["validation"][0])
        assert [hits,full]==entry["validation"][1:]
    original=original_weight("rl")/"adapter_model.safetensors"
    final=checkpoint_path(ARM)/"adapter_model.safetensors"
    assert sha(final)==table[choice]["sha256"]==selected["sha256"]
    left,right=tensors(original),tensors(final)
    assert left.keys()==right.keys()
    n=sum(v.size for v in left.values())
    assert n==10469376
    changed=sum(not np.array_equal(left[x],right[x]) for x in left)
    delta=math.sqrt(sum(np.linalg.norm(left[x]-right[x])**2 for x in left)/
                    sum(np.linalg.norm(v)**2 for v in left.values()))
    assert delta>0 and changed>0
    return dict(trainable=n,arrays=len(left),changed=changed,delta=float(delta),selection=selected)


def inspect(workers):
    jobs,best=comparison()
    header=read_json(DEST/"reward.json")
    assert len(header["optimizer"])==64
    assert {k:v for k,v in header.items() if k!="optimizer"}==definition()
    assert read_json(DEST/"protocol.json")==dict(read_json(TRAIN/"rl/protocol.json"),stage=ARM,start=header["parent"])
    records=read_json(DEST/"log.json")
    assert len(records)==len(jobs)==165
    tasks=[]
    files={}
    summary=Counter()
    windows=defaultdict(Counter)
    details=[]
    for (i,k,names),log in zip(jobs,records,strict=True):
        assert (i,k,names)==(log["index"],log["k"],log["names"])
        path=DEST/"rollouts"/f"{i:03}.json.gz"
        files[path.name]=sha(path)
        new=load(path)
        old=load(TRAIN/"rl/rollouts"/path.name)
        if i==60:identical=new["traces"]==old["traces"]
        assert len(new["traces"])==len(old["traces"])==6*len(names)
        stats=Counter()
        for j,(key,entry) in enumerate(zip(names,new["groups"],strict=True)):
            assert LEVELS[key]["split"]=="train" and (key,k,best[key])==(entry["key"],entry["k"],entry["prior"])
            m=len(LEVELS[key]["path"])
            amount=(score(m,k)-score(m,best[key]))/10
            near(amount,entry["extra"])
            cases=new["traces"][6*j:6*(j+1)]
            wins=[int(t["status"]=="advance") for t in cases]
            assert sum(wins)==entry["wins"]
            checks=entry["continuation"]
            assert len(checks)==(0 if any(wins) else 6)
            for rep,t in enumerate(cases):
                before=old["traces"][j*6+rep]
                assert all(t[f]==before[f] for f in ("key","k","initial","seed"))
                assert t["seed"]==SEED+10000*i+100*j+rep
                tasks.append((t,(checks[rep] if checks else None)))
                stats["actions"]+=len(t["events"])
            if any(wins):best[key]=k
            extra=not any(wins) and len(set(checks))==2
            assert extra==entry["first_only"]
            rewards=[amount*v for v in wins] if any(wins) else [.5*x for x in checks]
            for rep,v in enumerate(rewards):
                near(v-mean(rewards[:rep]+rewards[rep+1:]),entry["advantages"][rep])
            stats.update(episodes=6,groups=1,first_only=int(extra),mixed=int(0<sum(wins)<6),wins=sum(wins))
            details.append(dict(key=key,k=k,m=m,prior=entry["prior"],wins=wins,continued=checks,
                                advantages=entry["advantages"]))
        for tag in ("wins","actions","mixed","episodes","first_only"):assert stats[tag]==log[tag]
        assert all(math.isfinite(log[tag]) for tag in ("loss","norm","drift"))
        if stats["mixed"]+stats["first_only"]==0:assert log["norm"]==0
        stats.update(updates=int(log["norm"]>0),batches=1)
        summary.update(stats)
        windows[str(k)].update(stats)
    assert len(tasks)==7704 and len(details)==1284 and summary["first_only"]>0
    with get_context("fork").Pool(workers,maxtasksperchild=45) as pool:
        source=((t,w is not None) for t,w in tasks)
        count=0
        for j,((t,w),(n,checked)) in enumerate(zip(tasks,pool.imap(verify_group,source,chunksize=9),strict=True),1):
            assert w==checked
            count+=n
            if j%1000==0:print("Verified credit trajectories",j,flush=True)
    assert count==summary["actions"]
    adapter=confirm_adapter()
    save(OUT/"checked/credit-training.json",dict(protocol=header,counts=dict(summary),windows=windows,
        groups=details,identical_first_batch=identical,adapter=adapter,files=files,
        log=sha(DEST/"log.json"),verifier=sha(Path(__file__))))
    print("Verified continuation training",dict(summary),identical,adapter["selection"]["tag"])


def preflight():
    data=read_json(OUT/"checked/first-credit.json")
    assert data["script"]==sha(HERE/"reach4_finish_credit.py")
    plan,best=comparison()
    count=Counter()
    for (i,k,names) in plan:
        batch=load(TRAIN/"rl/rollouts"/f"{i:03}.json.gz")
        for entry in batch["groups"]:
            key=entry["key"]
            ref=next(v for v in data["groups"] if v["key"]==key and v["k"]==k)
            assert entry["prior"]==best[key]
            a,flag=advantages(entry["advantages"],ref["wins"],ref["continued"])
            if any(ref["wins"]):
                best[key]=k
                assert entry["advantages"]==a
            if flag:assert not any(ref["wins"]) and len(set(ref["continued"]))==2
            near(0,sum(a))
            count.update(groups=1,active=int(max(a)-min(a)>1.e-8),first=int(flag))
    assert count["groups"]==1284 and count["active"]==566 and count["first"]==388
    print("Verified original comparison",dict(count))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("preflight","train","early","full"))
    p.add_argument("--workers",type=int,default=4)
    cfg=p.parse_args()
    if cfg.mode=="preflight":preflight()
    elif cfg.mode=="train":inspect(cfg.workers)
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
