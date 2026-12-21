"""Exhaustively score all possible handoffs. Supports restart between deterministic chunks."""
import argparse
import time
import os
import json
import torch
from network import info
from reach4_core import (ROOT,STAGES,SEED,proof,keys,sha,save,read_json,dump,load,schedule,
                          assemble,reference,blank_bases,compute_layer,restore_layer,MANIFEST,weight,LEVELS)
from reach4_infer import Driver,load_policy
from reach4_metric import score


def run(stage,split="test",ids=None,out=None,driver=None,through=0):
    t0=time.monotonic()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    destination=out if out is not None else ROOT/stage/split
    ids=keys(split) if ids is None else list(ids)
    assert ids and len(set(ids))==len(ids) and all(LEVELS[k]["split"]==split for k in ids)
    cfg=dict(scripts=proof(),stage=stage,split=split,keys=ids,manifest=MANIFEST,model="Qwen3.5-4B",
             seed=SEED,runtime=info(),precision="bf16",weights=(sha(weight(stage)/"adapter_model.safetensors")
             if stage!="base" else None),trace="entire",order="ascending",batch=80,cap=20480,
             exact_graphs=os.environ.get("REACH4_GRAPHS")=="1")
    proto=destination/"protocol.json"
    if proto.exists():assert read_json(proto)==cfg
    else:save(proto,cfg)
    final=destination/"summary.json"
    if final.is_file():
        value=read_json(final)
        assert assemble(destination)==value
        print("Reused completed stage",stage,split,value["summary"]["all"]["mean"],flush=True)
        return value
    if driver is None:driver=Driver(load_policy(stage))
    print("Starting evaluation",stage,split,len(ids),time.asctime(),flush=True)
    first=destination/"prefixes.json.gz"
    state=destination/"progress.json"
    prefix,idx=reference(ids)
    if not first.exists():dump(first,prefix)
    else:assert load(first)==prefix
    bases=blank_bases(prefix)
    assert list(bases)==ids
    work=schedule(bases)
    print("Windows in ascending order",1,len(work),flush=True)
    assert through>=0
    present=[i for i in range(1,len(work)+1) if (destination/"parts"/f"{i:03}.json.gz").is_file()]
    assert present==list(range(1,len(present)+1))
    physical=0
    previous=None
    best={name:0 for name in ids}
    total=0
    for k,group in enumerate(work,1):
        if through and k>through:
            print("Completed partial range",stage,through,"lower bound",round(provisional,6),flush=True)
            return report
        # Fix cache boundaries irrespective of whether a planned pause is used.
        if k==11 or k%20==1:
            driver.rules.clear()
            driver.actions.clear()
        target=destination/"parts"/f"{k:03}.json.gz"
        if target.is_file():
            data=load(target)
            restore_layer(bases,group,data,k)
        else:
            data=compute_layer(driver,bases,idx,group,k,previous)
            dump(target,data)
        previous=dict(k=k,results=data["results"])
        total+=len(group)
        physical+=len(group)+sum(len(q["events"])-1 for q in data["trials"])
        wins=0
        for name,(status,steps,first_at) in data["results"].items():
            if status=="advance":
                wins+=1
                best[name]=k
        provisional=sum(score(len(bases[name]["actions"]),v) for name,v in best.items())/len(best)
        report=dict(stage=stage,split=split,k=k,through=len(work),n=len(group),wins=wins,starts=total,
                    lower_bound=round(provisional,6),decisions=physical,
                    seconds=round(time.monotonic()-t0,2),**driver.info())
        save(state,report)
        print("Window",json.dumps(report),flush=True)
    v=assemble(destination)
    assert physical==v["distinct_decisions"]
    save(final,v)
    print("Scores",stage,split,[(label,round(s["mean"],5),s["positive"],s["full"])
          for label,s in v["summary"].items()],"elapsed",round(time.monotonic()-t0,1),flush=True)
    return v


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stages",nargs="+",choices=STAGES,default=["base","sft","old"])
    p.add_argument("--split",choices=("test","dev"),default="test")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--through",type=int,default=0,help="Stop after this ascending layer. Zero runs all.")
    args=p.parse_args()
    for stage in args.stages:
        if args.pilot:
            selected=[]
            for src in ("official","custom"):
                ids=[k for k in keys("dev") if LEVELS[k]["source"]==src]
                selected.append(min(ids,key=lambda k:abs(len(LEVELS[k]["path"])-(21 if src=="official" else 9))))
            run(stage,"dev",selected,ROOT/"pilot"/stage)
        else:run(stage,args.split,through=args.through)
        if len(args.stages)>1:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    print("Scheduled evaluations complete",flush=True)


if __name__=="__main__":main()
