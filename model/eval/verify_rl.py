"""Verify reward, group baseline and all policy-sampled steps on the local engine."""
from world import HERE, DS, read_json, save, LEVELS, keys
from verify import verify_task
from collections import Counter
import argparse, hashlib, math, multiprocessing as mp

def check(root,options=False):
    directory=HERE/root/"rl"
    config=read_json(directory/"args.json")
    log=read_json(directory/"training.json")
    assert len(log)==len(config["jobs"])
    replicas=config["args"]["replicas"]
    phases=["suffix","reset"]
    source_counts={phase:{src:Counter() for src in ("official","custom")} for phase in phases}
    all_rows=[]
    archive=hashlib.sha256()
    for filename in ("args.json","training.json"):
        archive.update((directory/filename).read_bytes())
    byphase={phase:[] for phase in phases}
    for i,(entry,(phase,block)) in enumerate(zip(log,config["jobs"],strict=True),1):
        assert entry["phase"]==phase and entry["index"]==i
        file=directory/"rollouts"/f"{i:03d}.json"
        archive.update(file.read_bytes())
        records=read_json(file)
        assert len(records)==len(block)*replicas
        n,grad,informative=0,0,[]
        for j,(key,tail) in enumerate(block):
            byphase[phase].append(key)
            assert LEVELS[key]["split"]=="train" and (tail==0)==(phase=="reset")
            group=records[j*replicas:(j+1)*replicas]
            assert all(r["key"]==key and r["tail"]==tail for r in group)
            assert len({r["seed"] for r in group})==replicas
            assert len({r["start"] for r in group})==1
            wins=sum(r["status"]=="advance" for r in group)
            assert wins==entry["per_group"][j]
            count=source_counts[phase][LEVELS[key]["source"]]
            count.update(dict(groups=1,wins=wins,n=replicas,steps=sum(len(r["steps"]) for r in group)))
            n+=wins
            if 0<wins<replicas:
                informative.append(key)
                grad+=sum(len(r["steps"]) for r in group)
                count.update(dict(informative=1,grad_steps=sum(len(r["steps"]) for r in group)))
        assert entry["effective"]==informative
        assert (entry["grad_moves"],entry["success"])==(grad,n)
        assert entry["moves"]==sum(len(r["steps"]) for r in records)
        if informative:
            assert math.isfinite(entry["loss"]) and entry["norm"]>0
        all_rows.extend(records)
    for phase in phases:
        assert sorted(byphase[phase])==sorted(keys("train"))
    with mp.get_context("fork").Pool(5,maxtasksperchild=20) as pool:
        out=[result for result in pool.imap(verify_task,[(r,options) for r in all_rows],chunksize=3)]
    result=dict(count=len(out),steps=sum(n for n,w in out),success=sum(w for n,w in out),by_source=source_counts,
                sha256=archive.hexdigest(),candidates=options)
    save(directory/"verified-rl.json",result)
    print(root,result,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+")
    p.add_argument("--options",action="store_true")
    args=p.parse_args()
    for path in args.paths:
        check(path,args.options)
