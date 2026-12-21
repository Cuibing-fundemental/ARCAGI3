"""Continue the chosen 4B RL policy from k=3 with first-action credit on all-failed groups."""
import argparse
from collections import Counter
from math import sqrt
import os
from pathlib import Path
import time

from reach4_core import (ROOT,SEED,HERE,LEVELS,sha,save,read_json,digest,dump,load,
                         weight as original_weight,source_signature)
from reach4_history import sha_text
from reach4_learning import TRAIN,REPLICAS,MAX_K,curriculum,credit
from reach4_finish_credit import finish_reference,value

ARM="credit"
START=2
STRENGTH=.5
DEST=TRAIN/ARM


def checkpoint_path(stage):
    return DEST/"final" if stage==ARM else original_weight(stage)


def comparison():
    stages=read_json(TRAIN/"rl/selection.json")
    assert stages["tag"]=="through-2"
    assert stages["sha256"]==sha(original_weight("rl")/"adapter_model.safetensors")
    plan=curriculum()
    records=read_json(TRAIN/"rl/log.json")
    assert len(records)==len(plan)==224
    prior=Counter()
    for i,(k,names) in enumerate(plan,1):
        assert (k,names)==(records[i-1]["k"],records[i-1]["names"])
        if k>START:continue
        data=load(TRAIN/"rl/rollouts"/f"{i:03}.json.gz")
        for g in data["groups"]:
            if g["wins"]:prior[g["key"]]=k
    jobs=[(i,k,ids) for i,(k,ids) in enumerate(plan,1) if k>START]
    assert len(jobs)==165 and jobs[0][0]==60 and sum(len(a[2]) for a in jobs)==1284
    return jobs,prior


def definition():
    return dict(scripts=source_signature(("reach4_finish_credit","reach4_credit")),
        strength=STRENGTH,maximum=MAX_K,continue_after=START,checkpoints=[5,10],
        method="First-action credit only when all six sampled attempts fail",
        reference="Use only the fixed remainder of the same training trajectory",
        parent=sha(original_weight("rl")/"adapter_model.safetensors"))


def advantages(gap_values,success,recovery):
    if any(success):return gap_values,False
    values=[STRENGTH*(r-(sum(recovery)-r)/(REPLICAS-1)) for r in recovery]
    assert abs(sum(values))<1.e-9
    return values,len(set(recovery))==2


def drive():
    import torch
    from network import seed_all
    from reach4_train import (protocol,load_train,RL_LR,collection,update,checkpoint,
                              evaluate_dev,choose,RULE_GRAD)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    jobs,best=comparison()
    t0=time.monotonic()
    seed_all(SEED)
    parent=original_weight("rl")
    protocol(ARM,DEST,parent)
    optimizer_path=TRAIN/"rl/through-2/optim.pt"
    extra=definition()|dict(optimizer=sha(optimizer_path))
    fp=DEST/"reward.json"
    if fp.is_file():assert read_json(fp)==extra
    else:save(fp,extra)
    prior=read_json(TRAIN/"rl/protocol.json")
    actual=read_json(DEST/"protocol.json")
    assert actual==dict(prior,stage=ARM,start=extra["parent"])
    if (DEST/"selection.json").exists():
        assert read_json(DEST/"selection.json")["sha256"]==sha(checkpoint_path(ARM)/"adapter_model.safetensors")
        print("Credit model already available",flush=True)
        return
    log=[]
    table=[]
    progress=DEST/"resume.json"
    if progress.exists():
        resume=read_json(progress)
        parent=DEST/resume["folder"]
        assert resume["adapter"]==sha(parent/"adapter_model.safetensors")
        optimizer_path=parent/"optim.pt"
        assert sha(optimizer_path)==resume["optimizer"]
        log=resume["log"]
        table=resume["table"]
        best=Counter(resume["best"])
    p=load_train(parent)
    optimizer=torch.optim.AdamW(p.params,lr=RL_LR,weight_decay=0.,fused=True)
    optimizer.load_state_dict(torch.load(optimizer_path,map_location="cuda",weights_only=True))
    assert len(optimizer.state)==132 and RL_LR==8e-6 and RULE_GRAD==.2
    elapsed=log[-1]["elapsed"] if log else 0
    for j,(i,k,names) in enumerate(jobs):
        if j<len(log):continue
        seed_all(SEED+i*17)
        traces,raw=collection(p,k,names,i)
        if i==60:
            before=load(TRAIN/"rl/rollouts/060.json.gz")
            print("First continuation batch identical",before["traces"]==traces,flush=True)
        rows=[]
        details=[]
        for z,name in enumerate(names):
            block=slice(z*REPLICAS,(z+1)*REPLICAS)
            subset=traces[block]
            wins=[int(t["status"]=="advance") for t in subset]
            previous=best[name]
            gain,normal=credit(len(LEVELS[name]["path"]),k,previous,wins)
            checks=[value(t) for t in subset] if not any(wins) else []
            signals,extra_group=advantages(normal,wins,checks)
            details.append(dict(key=name,k=k,prior=previous,extra=gain,wins=sum(wins),
                continuation=checks,first_only=extra_group,advantages=signals))
            if any(wins):best[name]=k
            for t,samples,amount in zip(subset,raw[block],signals,strict=True):
                if not amount:continue
                if extra_group:
                    event=t["events"][0]
                    keep=1+int(len(event[5])>1)
                    samples=samples[:keep]
                    assert sha_text(samples[-1][0])==event[3]
                    if keep==2:assert sha_text(samples[0][0])==event[2]
                scale=amount/(len(names)*REPLICAS*sqrt(k))
                rows.extend((v,scale) for v in samples)
        stats=update(p,rows,optimizer)
        dump(DEST/"rollouts"/f"{i:03}.json.gz",dict(groups=details,traces=traces))
        row=dict(index=i,k=k,names=names,wins=sum(t["status"]=="advance" for t in traces),
            mixed=sum(0<d["wins"]<REPLICAS for d in details),episodes=len(traces),
            first_only=sum(d["first_only"] for d in details),actions=sum(len(t["events"]) for t in traces),
            elapsed=round(elapsed+time.monotonic()-t0,2),**stats)
        log.append(row)
        save(DEST/"log.json",log)
        print("First credit",i,len(jobs)+59,k,row["wins"],row["mixed"],row["first_only"],
              round(row["norm"],5),row["elapsed"],flush=True)
        last=j+1==len(jobs) or jobs[j+1][1]!=k
        if last or i%15==0:
            place=DEST/(f"through-{k}" if last else f"step-{i}")
            signature=checkpoint(p,place)
            torch.save(optimizer.state_dict(),place/"optim.pt")
            if last and k in extra["checkpoints"]:
                table.append(dict(tag=place.name,sha256=signature,validation=evaluate_dev(p,place)))
            save(progress,dict(folder=place.name,adapter=signature,optimizer=sha(place/"optim.pt"),
                 log=log,best=dict(best),table=table))
    assert len(log)==165 and len(table)==2
    choose(DEST,table)
    print("Finished supplementary credit training",sum(b["first_only"] for b in log),flush=True)


def evaluate(through):
    import reach4_eval
    import reach4_infer
    cfg=read_json(DEST/"reward.json")
    assert len(cfg.pop("optimizer"))==64 and cfg==definition()
    assert read_json(DEST/"selection.json")["sha256"]==sha(checkpoint_path(ARM)/"adapter_model.safetensors")
    assert reach4_eval.weight is reach4_infer.weight is original_weight
    reach4_eval.weight=reach4_infer.weight=checkpoint_path
    reach4_eval.run(ARM,through=through)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("train","early","full"))
    a=parser.parse_args()
    if a.mode=="train":drive()
    else:evaluate(10 if a.mode=="early" else 0)
