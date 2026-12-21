"""Audit stage identities, selection, archived labels and local replay evidence."""
from collections import Counter
from functools import lru_cache
import hashlib
import argparse
import math
import numpy as np
from world import HERE, DS, LEVELS, read_json, save, keys
from analyze import OUT
from perception import manual_text

RUNS=HERE/"runs"
JOBS={"main4":("4B",4711),"main9":("9B",4711),"repeat4":("4B",4712),
      "repeat9":("9B",4712),"oriented":("4B",4711)}
MANUAL=read_json(DS/"manuals.json")
PANEL={p["id"] for questions in MANUAL.values() for p in questions}
ABC="ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

@lru_cache(maxsize=None)
def dataset(name):
    return read_json(DS/name)

def manual(folder):
    record=read_json(folder/"manual.json")
    a=record["answers"]
    assert set(a)==PANEL and all(0<=v<=5 for v in a.values())
    assert record["text"]=={k:manual_text(rows,a) for k,rows in MANUAL.items()}
    return a

def actions(file,split):
    pred=read_json(file)
    truth=dataset(f"actions_{split}.json")
    labels=dataset(f"labels_{split}.json")
    for row,r,l in zip(pred,truth,labels,strict=True):
        assert (row["key"],row["t"])==(r["key"],r["t"])==(l["key"],l["t"])
        assert list(row["options"])==list(r["options"])
        assert all(math.isfinite(x) for x in row["options"].values())
        choice=max(sorted(row["options"]),key=row["options"].get)
        chosen=r["options"][choice]
        assert choice==row["choice"] and chosen==row["picked"]
        assert row["correct"]==(choice in l["same"]) and row["covered"]==bool(l["same"])
        assert row["switch"]==r["switch"] and row["last"]==r["last"]
        assert row["expert"]==r["action"] and row["exact"]==(chosen==r["action"])
        assert row["click"]==(r["action"]>=4096) and row["clicked"]==(chosen>=4096)
    return sum(row["correct"] for row in pred)

def probes(folder,split):
    a=actions(folder/f"{split}-actions.json",split)
    out=read_json(folder/f"{split}-rules.json")
    truth=dataset(f"rule_{split}.json")
    for row,r in zip(out,truth,strict=True):
        assert (row["name"],row["kind"],row["truth"])==(r["name"],r["kind"],r["y"])
        assert row["choice"] in range(6)
    return a,sum(row["choice"]==row["truth"] for row in out)

def rollout(folder,filename,split,tail=0,aux=False):
    path=folder/filename
    results=read_json(folder/"verified.json")[filename]
    assert results["sha256"]==sha(path) and results["candidates"],path
    rows=read_json(path)
    ids=[k for k in keys(split) if split!="train" or LEVELS[k]["index"]==0]
    assert [r["key"] for r in rows]==ids
    assert all(r["tail"]==tail and r["status"]!="running" for r in rows)
    if filename.startswith("sample-"):
        seed=int(path.stem.split("-")[1])
        assert all(r["seed"]==seed for r in rows)
    n=len(rows)
    moves=sum(len(r["steps"]) for r in rows)
    win=sum(r["status"]=="advance" for r in rows)
    labels=("n","steps","wins") if aux else ("count","moves","successes")
    assert (n,moves,win)==tuple(results[k] for k in labels)
    return {"n":n,"steps":moves,"wins":win}

def eval_stage(folder,model=True):
    out={}
    if model:
        manual(folder)
        a,r=probes(folder,"test")
        out.update(action_correct=a,rule_correct=r,easy=rollout(folder,"train-easy.json","train"))
    for n in (0,1,3,5):
        label=f"tail{n}" if n else "full"
        out[label]=rollout(folder,f"test-{label}.json","test",n)
    return out

def ablate(root):
    results={}
    for stage in ("sft","rl"):
        path=root/"checks"/stage
        bg={}
        cfg=read_json(path/"config.json")
        assert cfg["stage"]==stage and cfg["args"]["seeds"]==[8173,8174,8175]
        bg["train_correct"]=actions(path/"train-actions.json","train")
        files=["no-rules","statistics","sample-8173","sample-8174","sample-8175"]
        if stage=="rl": files+=["sft-rules"]
        for f in files:
            bg[f]=rollout(path,f+".json","test",0,True)
        results[stage]=bg
    return results

def job(name,check_ablation):
    size,seed=JOBS[name]
    root=RUNS/name
    cfg=read_json(root/"sft-config.json")
    args=cfg["args"]
    assert cfg["counts"]==dict(action=3335,not_representable=267,effect=988,object=910,goal=988)
    assert args["size"]==size and args["seed"]==seed and args["precision"]=="bf16"
    assert (args["rank"],args["layers"],args["epochs"],args["lr"])==(16,12,3,8e-5)
    trace=read_json(root/"sft-log.json")
    assert len(trace)==1167
    assert all(r["step"]==i and math.isfinite(r["loss"]) and math.isfinite(r["norm"]) for i,r in enumerate(trace,1))
    val=[]
    for i in (1,2,3):
        path=root/f"epoch{i}"
        manual(path)
        a,r=probes(path,"dev")
        x=rollout(path,"dev-full.json","dev")
        y=rollout(path,"dev-tail3.json","dev",3)
        assert [x["wins"],y["wins"],a,r]==read_json(path/"dev.json")
        val.append([x["wins"],y["wins"],a,r])
    selected=val.index(max(val))+1
    assert read_json(root/"selection.json")==dict(scores=val,epoch=selected)
    sup=root/f"epoch{selected}"
    a,b=manual(sup),manual(root/"sft")
    report=dict(size=size,seed=seed,selection=selected,dev=val,manual_agreement=sum(a[k]==b[k] for k in a))
    weights=read_json(root/"weights.json")
    for path,digest in zip((sup,root/"rl/reset"),weights["sha256"],strict=True):
        assert sha(path/"adapter_model.safetensors")==digest
        conf=read_json(path/"adapter_config.json")
        assert conf["base_model_name_or_path"].endswith("Qwen3.5-"+size)
        assert conf["r"]==16 and conf["lora_alpha"]==32 and len(conf["layers_to_transform"])==12
    assert weights["changed"] and weights["norm_ratio"]>0
    rl=root/"rl"
    data=read_json(rl/"args.json")
    assert data["from_epoch"]==sup.name
    b=data["args"]
    for k in ("size","seed","layers","rank","precision","inference","batch"):
        assert args[k]==b[k]
    assert b["temperature"]==1.15 and b["replicas"]==6 and b["lr"]==6e-6
    verified=read_json(rl/"verified-rl.json")
    assert verified["count"]==2808 and verified["candidates"]
    archive=hashlib.sha256()
    logs=[rl/"args.json",rl/"training.json"]+sorted((rl/"rollouts").glob("*.json"))
    assert len(logs)==54
    for file in logs: archive.update(file.read_bytes())
    assert verified["sha256"]==archive.hexdigest()
    report["rl_training"]=verified
    for stage in (["sft","rl"] if name.startswith("repeat") else ["base","sft","rl"]):
        report[stage]=eval_stage(root/stage)
    if name.startswith("main") and check_ablation: report["checks"]=ablate(root)
    print("Verified",name,"selected",selected,"manual agreement",report["manual_agreement"],"of",len(PANEL),
        "test wins",[report[k]["full"]["wins"] for k in ("base","sft","rl") if k in report],flush=True)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="*")
    p.add_argument("--checks",action="store_true")
    args=p.parse_args()
    assert sha(DS/"manifest.json")=="948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3"
    out={"controls":{tag:eval_stage(RUNS/"controls"/tag,False) for tag in ("nearest","random")}}
    for name in args.runs or JOBS:
        out[name]=job(name,args.checks)
    if not args.runs and args.checks:
        save(OUT/"audit.json",out)
        print("All jobs passed")
    else:
        save(OUT/"audit-partial.json",out)

if __name__=="__main__":
    main()
