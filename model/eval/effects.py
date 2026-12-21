"""Paired policy interventions and replication estimates, separate from primary tests."""
import numpy as np
from pathlib import Path
from world import HERE, LEVELS, keys, read_json, save
from analyze import paired, action_summary, OUT

def vector(file):
    rows=read_json(file)
    assert sorted(r["key"] for r in rows)==sorted(keys("test"))
    return {r["key"]:int(r["status"]=="advance") for r in rows}

def contrast(before,after):
    idx=keys("test")
    stats=paired([k[:4] for k in idx],[after[k]-before[k] for k in idx])
    return dict(stats,before=sum(before.values()),after=sum(after.values()),
            plus=[k for k in idx if after[k]>before[k]],minus=[k for k in idx if after[k]<before[k]])

def mean_vec(sets):
    return {k:float(np.mean([x[k] for x in sets])) for k in keys("test")}

def summarize(root):
    by={}
    sampled={}
    for stage in ("base","sft","rl","suffix"):
        folder=root/"checks"/stage
        if not folder.exists(): continue
        scores={}
        if (folder/"train-actions.json").exists():
            scores["train"]=action_summary(read_json(folder/"train-actions.json"))
        base=vector(root/stage/"test-full.json" if stage!="suffix" else folder/"own.json")
        for name in ["no-rules","sft-rules","no-repeat-penalty","statistics"]:
            p=folder/f"{name}.json"
            if p.exists(): scores[name]=contrast(base,vector(p))
        files=sorted(folder.glob("sample-*.json"))
        if files:
            samples={f.stem:vector(f) for f in files}
            sampled[stage]=samples
            scores["draws"]={n:sum(v.values()) for n,v in samples.items()}
            scores["draw_mean"]=sum(mean_vec(samples.values()).values())
        by[stage]=scores
    if "rl" in sampled and "sft" in sampled:
        seeds=sorted(set(sampled["rl"])&set(sampled["sft"]))
        if seeds:
            by["sample-effect"]=contrast(*[mean_vec([sampled[stage][seed] for seed in seeds]) for stage in ("sft","rl")])
    return by

def replicated(tag):
    records={}
    for run in sorted((HERE/"runs").glob("*"+tag)):
        if not (run/"rl/test-full.json").exists(): continue
        records[run.name]=[vector(run/stage/"test-full.json") for stage in ("sft","rl")]
    if not records: return {}
    return dict(individual={k:contrast(*v) for k,v in records.items()},
                average=contrast(*[mean_vec([v[i] for v in records.values()]) for i in (0,1)]))

if __name__=="__main__":
    by={}
    for size in ["4","9"]:
        group=HERE/"runs"/("main"+size)
        by[size]=dict(checks=summarize(group),replication=replicated(size))
        rep=by[size]["replication"]
        if rep: print(size,"replication",rep["average"])
        for k,v in by[size]["checks"].items():
            print(size,k,{t:r for t,r in v.items() if t!="train"})
    save(OUT/"effects.json",by)
