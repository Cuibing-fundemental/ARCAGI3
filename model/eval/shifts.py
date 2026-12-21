"""Measure how the RL update changed the policy on common held-out screens, with each stage using its own rules."""
from world import HERE, LEVELS, read_json, save
from analyze import OUT, avg
from collections import Counter
import numpy as np

def logsoftmax(d,keys):
    v=np.array([d[z] for z in keys])
    v=v-v.max()
    return v-np.log(np.exp(v).sum())

def compare(stage_a,stage_b):
    x,y=[read_json(p/"test-actions.json") for p in (stage_a,stage_b)]
    z=[]
    for a,b in zip(x,y,strict=True):
        assert (a["key"],a["t"])==(b["key"],b["t"])
        assert a["options"].keys()==b["options"].keys()
        s=a["options"].keys()
        u=logsoftmax(a["options"],s)
        v=logsoftmax(b["options"],s)
        z.append(dict(kl=float((np.exp(u)*(u-v)).sum()),tv=float(np.abs(np.exp(u)-np.exp(v)).sum()/2),
            different=a["choice"]!=b["choice"],better=b["correct"] and not a["correct"],
            worse=a["correct"] and not b["correct"]))
    rows={name:avg(r[name] for r in z) for name in z[0]}
    runs=[{r["key"]:r for r in read_json(p/"test-full.json")} for p in [stage_a,stage_b]]
    common=[]
    for k in runs[0]:
        first,second=[r[k] for r in runs]
        assert first["start"]==second["start"]
        n=0
        for a,b in zip(first["steps"],second["steps"]):
            if a[0]!=b[0]: break
            assert a[1]==b[1]
            n+=1
        common.append((n,n==len(first["steps"])==len(second["steps"])))
    rows.update(same_path=sum(b for n,b in common),changed_first=sum(n==0 for n,b in common),
                median_prefix=float(np.median([n for n,b in common])))
    left,right=[read_json(p/"manual.json") for p in (stage_a,stage_b)]
    for tag in ("answers","text"):
        rows["same_"+tag]=sum(left[tag][k]==s for k,s in right[tag].items())
    if stage_b.name=="rl":
        log=read_json(stage_b/"training.json")
        rows["avg_abs_replay_logp"]=sum(r.get("mean_logp_drift",0)*r["grad_moves"] for r in log)/sum(r["grad_moves"] for r in log)
    return rows

if __name__=="__main__":
    summary={}
    for path in sorted((HERE/"runs").glob("*/sft/test-actions.json")):
        root=path.parent.parent
        summary[root.name]={}
        for a,b in [("base","sft"),("sft","rl")]:
            if all((root/k/"test-actions.json").exists() and (root/k/"test-full.json").exists() for k in (a,b)):
                changes=compare(root/a,root/b)
                summary[root.name][f"{a}-{b}"]=changes
                print(root.name,a,b,changes)
    save(OUT/"changes.json",summary)
