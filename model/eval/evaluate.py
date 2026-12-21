"""Identical constrained readouts and native game tests for every checkpoint."""
import os, json, time, argparse, gc
from pathlib import Path
import numpy as np
from network import Policy, ABC, config, info
from perception import prompt
from world import group, DS, HERE, read_json, save, keys, LEVELS
from play import evaluate

def actions(policy,manuals,split,out):
    data=read_json(DS/f"actions_{split}.json")
    labels=read_json(DS/f"labels_{split}.json")
    results=[]
    for start in range(0,len(data),512):
        chunk=data[start:start+512]
        scores=policy.predict([policy.encode(prompt(r,manuals[group(r["key"])]),r["options"]) for r in chunk])
        for row,lab,v in zip(chunk,labels[start:start+512],scores):
            assert row["key"]==lab["key"] and row["t"]==lab["t"]
            c=ABC[int(v.argmax())]
            a=row["options"][c]
            options={ch:float(v[ABC.index(ch)]) for ch in row["options"]}
            results.append(dict(key=row["key"],t=row["t"],picked=a,expert=row["action"],correct=c in lab["same"],
                    covered=bool(lab["same"]),exact=a==row["action"],click=row["action"]>=4096,clicked=a>=4096,
                    switch=row["switch"],last=row["last"],options=options,choice=c))
        if start%1024==0: print("Actions",split,len(results),len(data),flush=True)
    save(out/(split+"-actions.json"),results)
    print("Match",sum(r["correct"] for r in results),len(results),flush=True)
    return results

def get_manual(policy,out):
    file=out/"manual.json"
    if file.exists():
        v=read_json(file)
        return v["answers"],v["text"]
    answers,manuals=policy.infer_manual()
    save(file,dict(answers=answers,text=manuals))
    return answers,manuals

def diagnostics(policy,out,split,manuals):
    rp=out/f"{split}-rules.json"
    if not rp.exists():
        panels=read_json(DS/f"rule_{split}.json")
        codes=policy.rules(panels)
        rows=[dict(name=p["name"],kind=p["kind"],truth=p["y"],choice=y) for p,y in zip(panels,codes,strict=True)]
        save(rp,rows)
        print("Rule extraction",sum(row["choice"]==row["truth"] for row in rows),len(rows),flush=True)
    ap=out/f"{split}-actions.json"
    if not ap.exists(): actions(policy,manuals,split,out)

def run_stage(policy,out,split="test",parts=("full","probes","tails"),mode="predicted",seed=4711,temp=0.):
    answers,manuals=get_manual(policy,out)
    if mode=="blank":
        manuals={g:"" for g in manuals}
    elif mode=="stat":
        manuals=policy.reference
    elif mode=="wrong":
        manuals=policy.compile({k:v^1 for k,v in answers.items()})
    if mode!="predicted": out=out/mode
    if temp>0: out=out/f"sample-{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if "full" in parts: evaluate(policy,manuals,out,split=split,temperature=temp,seed=seed)
    if "probes" in parts: diagnostics(policy,out,split,manuals)
    if "tails" in parts:
        for tail in (1,3,5):
            evaluate(policy,manuals,out,split=split,tail=tail,temperature=temp,seed=seed)
    if "train" in parts:
        panel=[k for k in keys("train") if LEVELS[k]["index"]==0]
        evaluate(policy,manuals,out,split="train",subset=panel,label="train-easy.json")
    if "norule" in parts:
        evaluate(policy,{g:"" for g in manuals},out,split=split,label="no-rule.json")
    print("Done",out,parts,flush=True)

def main():
    p=config(argparse.ArgumentParser())
    p.add_argument("--adapter")
    p.add_argument("--parts",nargs="+",default=["full","probes","tails","train"])
    p.add_argument("--split",default="test")
    p.add_argument("--mode",default="predicted")
    p.add_argument("--temperature",type=float,default=0.)
    args=p.parse_args()
    out=HERE/args.out
    save(out/"eval-args.json",dict(**vars(args),runtime=info()))
    policy=Policy(args)
    if args.adapter: policy.adapt(args.adapter,train=False)
    run_stage(policy,out,args.split,args.parts,args.mode,args.seed,args.temperature)

if __name__=="__main__":
    main()
