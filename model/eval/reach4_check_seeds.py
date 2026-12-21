"""Replay fixed-horizon RL training under independent draws, and verify all evaluation windows."""
import argparse
from collections import Counter
from math import isclose, isfinite
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from reach4_core import LEVELS, SEED, load, read_json, save, sha
from reach4_metric import score
from reach4_verify import OUT
from reach4_seeds import STREAMS, TRAIN, schedule, definition, path, original_weight
import reach4_check_train as original


def inspect(stage,workers):
    fixed=stage=="rl"
    seed=SEED if fixed else STREAMS[stage]
    folder=TRAIN/stage
    base=read_json(TRAIN/"rl/protocol.json")
    assert read_json(folder/"protocol.json")==dict(base,stage=stage,seed=seed)
    assert base["start"]==sha(original_weight("tuned")/"adapter_model.safetensors")
    if not fixed:assert read_json(folder/"stream.json")==definition(stage)
    plan=schedule()
    book=read_json(folder/"log.json")
    if not fixed:assert len(book)==59
    logs=book[:59]
    samples=[]
    summary=Counter()
    groups=[]
    files={}
    best=Counter()
    for i,((k,names),line) in enumerate(zip(plan,logs,strict=True),1):
        assert (i,k,names)==(line["index"],line["k"],line["names"])
        file=folder/"rollouts"/f"{i:03}.json.gz"
        files[file.name]=sha(file)
        data=load(file)
        traces=data["traces"]
        assert len(traces)==6*len(names)
        refs=load(TRAIN/"rl/rollouts"/file.name)["traces"]
        counts=Counter()
        for j,(name,info) in enumerate(zip(names,data["groups"],strict=True)):
            m=len(LEVELS[name]["path"])
            assert LEVELS[name]["split"]=="train" and info["key"]==name and info["k"]==k
            assert info["prior"]==best[name]
            reward=(score(m,k)-score(m,best[name]))/10
            assert isclose(reward,info["extra"])
            block=traces[j*6:j*6+6]
            for r,t in enumerate(block):
                ref=refs[j*6+r]
                assert t["key"]==name and t["k"]==k and t["initial"]==ref["initial"]
                assert t["seed"]==seed+i*10000+j*100+r==ref["seed"]+(seed-SEED)
                counts["actions"]+=len(t["events"])
            wins=[int(t["status"]=="advance") for t in block]
            assert sum(wins)==info["wins"] and len(info["advantages"])==6
            for r,adv in enumerate(info["advantages"]):
                assert isclose(adv,reward*(wins[r]-mean(wins[:r]+wins[r+1:])),abs_tol=1e-8)
            counts.update(groups=1,episodes=6,wins=sum(wins),mixed=int(0<sum(wins)<6))
            groups.append(dict(key=name,m=m,k=k,batch=i,within=j,prior=best[name],
                               first_seed=block[0]["seed"],wins=wins,advantages=info["advantages"]))
            if any(wins):best[name]=k
        for tag in ("episodes","wins","mixed","actions"):assert line[tag]==counts[tag]
        assert all(isfinite(line[v]) for v in ("loss","norm","drift"))
        if not counts["mixed"]:assert line["norm"]==0
        counts.update(batches=1,updates=int(line["norm"]>0))
        summary.update(counts)
        samples.extend(traces)
    assert len(groups)==460 and len(samples)==2760
    with get_context("fork").Pool(workers,maxtasksperchild=40) as pool:
        assert sum(pool.imap_unordered(original.episode,samples,chunksize=10))==summary["actions"]
    assert original.weight is original_weight
    original.weight=path
    try:adapter=original.adapter(stage)
    finally:original.weight=original_weight
    sel=adapter["selection"]
    assert sel["tag"]=="through-2" and (fixed or len(sel["candidates"])==1)
    assert (sel["sha256"]==sha(original_weight("rl")/"adapter_model.safetensors"))==fixed
    save(OUT/f"checked/{stage}-stream.json",dict(stage=stage,sample_seed=seed,schedule_seed=SEED,
        parent=base["start"],batches=files,log=sha(folder/"log.json"),summary=dict(summary),
        groups=groups,adapter=adapter,verifier=sha(Path(__file__))))
    print("Verified fixed schedule",stage,dict(summary),sel["candidates"][0]["validation"])


def evaluate(stage,workers):
    import reach4_verify as results
    import reach4_prefix as early
    import reach4_native as native
    assert early.weight is results.weight is original_weight
    early.weight=results.weight=path
    results.verify(stage,"test",workers,False)
    early.check(stage,10,workers)
    native.audit(stage,workers)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("rl",*STREAMS))
    p.add_argument("mode",choices=("train","full"))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    if a.mode=="train":inspect(a.stage,a.workers)
    else:evaluate(a.stage,a.workers)
