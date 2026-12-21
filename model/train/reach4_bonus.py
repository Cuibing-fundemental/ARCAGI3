"""Matched supplementary ablation: add observed rule support to the selected two-window RL curriculum."""
import argparse
from collections import Counter
from math import sqrt
import os
from pathlib import Path
import time

from reach4_core import (ROOT,SEED,HERE,LEVELS,sha,save,read_json,digest,dump,load,
                         weight as original_weight)
from reach4_history import sha_text
from reach4_learning import (TRAIN,REPLICAS,rule_target,from_start,curriculum,credit)

ARM="bonus"
MAXIMUM=2
COEFFICIENT=.25
DEST=TRAIN/ARM


def checkpoint_path(stage):
    return DEST/"final" if stage==ARM else original_weight(stage)


def setup():
    """The original schedule and reported comparison checkpoint must remain identical."""
    config=read_json(TRAIN/"rl/selection.json")
    assert config["tag"]=="through-2"
    previous=read_json(TRAIN/"rl/log.json")
    jobs=[(k,names) for k,names in curriculum() if k<=MAXIMUM]
    assert len(jobs)==59 and sum(len(names) for k,names in jobs)==460
    assert [(x["k"],x["names"]) for x in previous if x["k"]<=2]==jobs
    return jobs


def extra_protocol():
    return dict(script=sha(Path(__file__)),maximum=MAXIMUM,coefficient=COEFFICIENT,
        method="mean observed effect frequency times independent training frequency",
        schedule="first two windows, no checkpoint search",
        comparison=sha(original_weight("rl")/"adapter_model.safetensors"))


def auxiliary(t):
    """Only observations preceding the sentence and other training levels may confirm it."""
    name,k=t["key"],t["k"]
    assert LEVELS[name]["split"]=="train" and 1<=k<=MAXIMUM
    p=from_start(name,k)
    assert digest(p.e.grid)==t["initial"]
    quality=[]
    for a,sentence,rh,mh,index,rlog,alog,rlp,alp,after in t["events"]:
        q=p.ask()
        assert q.rules[index]==sentence and sha_text(q.rule_prompt)==rh
        _,evidence=rule_target(name,q,p.stream)
        quality.append(evidence[index])
        assert 0<=quality[-1]<=1
        p.play(a)
        assert digest(p.e.grid)==after
    return quality


def experiment():
    import torch
    from network import seed_all
    from reach4_train import (protocol,load_train,RL_LR,collection,update,checkpoint,
                              evaluate_dev,choose,RULE_GRAD)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    t0=time.monotonic()
    jobs=setup()
    extra=extra_protocol()
    seed_all(SEED)
    source=original_weight("tuned")
    protocol(ARM,DEST,source)
    supplement=DEST/"reward.json"
    if supplement.is_file():assert read_json(supplement)==extra
    else:save(supplement,extra)
    prior=read_json(TRAIN/"rl/protocol.json")
    current=read_json(DEST/"protocol.json")
    assert current==dict(prior,stage=ARM)
    if (DEST/"selection.json").is_file():
        assert read_json(DEST/"selection.json")["sha256"]==sha(checkpoint_path(ARM)/"adapter_model.safetensors")
        print("Already trained",ARM,flush=True)
        return
    p=load_train(source)
    assert RULE_GRAD==.2 and RL_LR==8e-6
    optimizer=torch.optim.AdamW(p.params,lr=RL_LR,weight_decay=0.,fused=True)
    best=Counter()
    log=[]
    for i,(k,names) in enumerate(jobs,1):
        seed_all(SEED+i*17)
        traces,raw=collection(p,k,names,i)
        if i==1:
            original=load(TRAIN/"rl/rollouts/001.json.gz")
            assert [t["seed"] for t in original["traces"]]==[t["seed"] for t in traces]
            print("First matched batch identical",traces==original["traces"],flush=True)
        signals=[auxiliary(t) for t in traces]
        rows=[]
        details=[]
        for j,name in enumerate(names):
            section=slice(j*REPLICAS,(j+1)*REPLICAS)
            wins=[int(t["status"]=="advance") for t in traces[section]]
            previous=best[name]
            gap,base=credit(len(LEVELS[name]["path"]),k,previous,wins)
            scores=[sum(series)/len(series) for series in signals[section]]
            relative=[COEFFICIENT*(s-(sum(scores)-s)/(len(scores)-1)) for s in scores]
            advantage=[x+y for x,y in zip(base,relative,strict=True)]
            assert abs(sum(advantage))<1.e-8
            details.append(dict(key=name,k=k,wins=sum(wins),prior=previous,extra=gap,support=scores,
                task_advantages=base,rule_advantages=relative,advantages=advantage))
            if any(wins):best[name]=k
            for samples,amount in zip(raw[section],advantage,strict=True):
                if abs(amount)<1.e-12:continue
                scale=amount/(len(names)*REPLICAS*sqrt(k))
                rows.extend((r,scale) for r in samples)
        stats=update(p,rows,optimizer)
        dump(DEST/"rollouts"/f"{i:03}.json.gz",dict(groups=details,traces=traces,signals=signals))
        item=dict(index=i,k=k,names=names,wins=sum(t["status"]=="advance" for t in traces),
            mixed=sum(0<d["wins"]<REPLICAS for d in details),episodes=len(traces),
            varied=sum(max(d["support"])-min(d["support"])>1e-10 for d in details),
            actions=sum(len(t["events"]) for t in traces),elapsed=round(time.monotonic()-t0,2),**stats)
        log.append(item)
        save(DEST/"log.json",log)
        print("Auxiliary",i,len(jobs),k,item["wins"],item["mixed"],item["varied"],
              round(item["norm"],5),item["elapsed"],flush=True)
    place=DEST/"through-2"
    signature=checkpoint(p,place)
    validation=evaluate_dev(p,place)
    choose(DEST,[dict(tag=place.name,sha256=signature,validation=validation)])
    print("Finished supplementary training",ARM,"seconds",round(time.monotonic()-t0,1),flush=True)


def evaluate(end):
    import reach4_eval
    import reach4_infer
    assert read_json(DEST/"reward.json")==extra_protocol()
    assert read_json(DEST/"selection.json")["sha256"]==sha(checkpoint_path(ARM)/"adapter_model.safetensors")
    assert reach4_eval.weight is reach4_infer.weight is original_weight
    # Extend only the checkpoint lookup in this separate process. All scoring, order and
    # verification functions are the frozen ones and original identifiers keep their paths.
    reach4_eval.weight=reach4_infer.weight=checkpoint_path
    reach4_eval.run(ARM,through=end)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("train","early","full"))
    a=parser.parse_args()
    if a.mode=="train":experiment()
    else:evaluate(10 if a.mode=="early" else 0)


if __name__=="__main__":main()
