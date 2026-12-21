"""Aggregate paired scale comparisons, barriers and reward sparsity from the archived jobs."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import numpy as np
from world import HERE, LEVELS, DS, keys, save, read_json
from analyze import paired, measurements, OUT, avg

RUNS=HERE/"runs"
SIZES=("4","9")
COHORTS=("main","repeat")
TEST=keys("test")

def len_class(k):
    n=len(LEVELS[k]["path"])
    return "short" if n<=5 else "medium" if n<=15 else "long"

def strata(key):
    src=LEVELS[key]["source"]
    bucket=len_class(key)
    return ["all",src,bucket,src+"-"+bucket]

def task_mix():
    result={}
    for part in ("train","dev","test"):
        rows=read_json(DS/f"actions_{part}.json")
        lab=read_json(DS/f"labels_{part}.json")
        stages=defaultdict(Counter)
        lengths=defaultdict(list)
        for key in keys(part):
            for bucket in strata(key):
                lengths[bucket].append(len(LEVELS[key]["path"]))
        for r,l in zip(rows,lab,strict=True):
            for bucket in strata(r["key"]):
                c=stages[bucket]
                c.update(dict(n=1,covered=int(bool(l["same"])),switch=int(r["switch"]),
                    clicks=int(r["action"]>=4096),covered_clicks=int(bool(l["same"]) and r["action"]>=4096)))
        for bucket,ns in lengths.items():
            stages[bucket].update(dict(levels=len(ns),median_length=float(np.median(ns)),min_length=min(ns),max_length=max(ns)))
        result[part]=stages
    return result

def rewards(path):
    log=read_json(path/"rl/training.json")
    result={}
    for phase in ("suffix","reset"):
        stats=defaultdict(Counter)
        batches=[r for r in log if r["phase"]==phase]
        for b in batches:
            records=read_json(path/"rl/rollouts"/f"{b['index']:03}.json")
            assert len(records)==6*len(b["per_group"])
            for j,wins in enumerate(b["per_group"]):
                group=records[j*6:j*6+6]
                k=group[0]["key"]
                assert wins==sum(r["status"]=="advance" for r in group) and LEVELS[k]["split"]=="train"
                moves=sum(len(r["steps"]) for r in group)
                for bucket in strata(k):
                    stats[bucket].update(dict(groups=1,n=6,wins=wins,all_loss=int(wins==0),all_win=int(wins==6),
                        informative=int(0<wins<6),moves=moves,with_advantage=moves if 0<wins<6 else 0))
        assert stats["all"]["groups"]==len(keys("train"))
        assert stats["all"]["with_advantage"]==sum(b["grad_moves"] for b in batches)
        result[phase]=dict(strata=stats,updates=sum(bool(r["effective"]) for r in batches),batches=len(batches))
    return result

def transitions(path):
    records=read_json(path/"test-full.json")
    labels={(m["key"],m["t"]):m for m in read_json(DS/"labels_test.json")}
    actions={(m["key"],m["t"]):m for m in read_json(DS/"actions_test.json")}
    stats=defaultdict(Counter)
    rows=[]
    for episode in records:
        k=episode["key"]
        win=episode["status"]=="advance"
        n=0
        reason="followed"
        prev=None
        for i,(z,h,top,changed) in enumerate(episode["steps"]):
            row=actions[k,i]
            lab=labels[k,i]
            # Only compare with reference on the shared visible prefix and action history.
            if z!=row["action"]:
                allowed={row["options"][c] for c in lab["same"]}
                if z in allowed:
                    reason="equivalent"
                elif not allowed:
                    reason="uncovered"
                elif prev==z and row["switch"]:
                    reason="repeat_instead"
                else:
                    reason="other"
                break
            n+=1
            prev=z
        else:
            assert win and n==len(LEVELS[k]["path"])
        rows.append(dict(key=k,won=win,prefix=n,reason=reason,status=episode["status"]))
        for name in strata(k):
            stats[name].update(dict(n=1,won=int(win),first_exact=int(n>0),prefix3_exact=int(n>=min(3,len(LEVELS[k]["path"]))),
                failed=int(not win),timeout=int(episode["status"] in ("cutoff","budget"))))
            if not win: stats[name][reason]+=1
    return dict(strata=stats,per_level=rows)

def linear_contrast(data,weights):
    y={}
    common=set.intersection(*(set(data[tag]) for tag in weights))
    for field in sorted(common):
        initial=data[next(iter(weights))][field]
        assert all(data[t][field].keys()==initial.keys() for t in weights)
        values=[sum(w*data[t][field][i][1] for t,w in weights.items()) for i in initial]
        y[field]=paired([v[0] for v in initial.values()],values)
        if field=="full":
            y[field]["point_wins"]=sum(values)
            y[field]["all_pairs_identical"]=all(d==0 for d in values)
    return y

def contrasts(data):
    out={}
    def add(label,terms):
        if all(t in data for t in terms): out[label]=linear_contrast(data,terms)
    for size in SIZES:
        for stage in ("sft","rl"):
            add(size+"-replicate-"+stage,{"repeat"+size+"-"+stage:1,"main"+size+"-"+stage:-1})
            terms={group+size+"-"+stage:.5 for group in COHORTS}
            terms["main"+size+"-base"]=-1
            add(size+"-mean-"+stage+"-vs-base",terms)
        add(size+"-mean-rl-vs-sft",{group+size+"-"+stage:w/2 for group in COHORTS for stage,w in [("rl",1),("sft",-1)]})
    for group in COHORTS+("mean",):
        subjects=COHORTS if group=="mean" else (group,)
        for stage in ("sft","rl"):
            terms={p+s+"-"+stage:w/len(subjects) for p in subjects for s,w in [("9",1),("4",-1)]}
            add(group+"-9-vs-4-"+stage,terms)
            add(group+"-9-vs-4-"+stage+"-gain-vs-base",{**terms,"main9-base":-1,"main4-base":1})
        add(group+"-9-vs-4-rl-gain-vs-sft",
                {p+s+"-"+stage:scale*w/len(subjects) for p in subjects for s,scale in [("9",1),("4",-1)]
                    for stage,w in [("rl",1),("sft",-1)]})
    for stage in ("base","sft","rl"):
        add("oriented-vs-main4-"+stage,{"oriented-"+stage:1,"main4-"+stage:-1})
    return out

def main():
    versions={}
    prefix={}
    rewards_by_run={}
    for root in sorted(RUNS.iterdir()):
        if not root.is_dir(): continue
        if (root/"rl/verified-rl.json").is_file():
            rewards_by_run[root.name]=rewards(root)
        for part in ("base","sft","rl"):
            p=root/part
            if (p/"test-actions.json").is_file() and (p/"test-full.json").is_file():
                label=f"{root.name}-{part}"
                versions[label]=measurements(p)
                prefix[label]=transitions(p)
    effects=contrasts(versions)
    out=dict(mix=task_mix(),training=rewards_by_run,paired=effects,prefix=prefix)
    save(OUT/"evidence.json",out)
    with (OUT/"contrasts.csv").open("w",newline="") as f:
        w=csv.writer(f)
        fields=["n","families","delta","lo","hi","p","up","down"]
        w.writerow(["comparison","metric"]+fields)
        for label,fields_by_name in effects.items():
            for field,row in fields_by_name.items():
                w.writerow([label,field]+[row[k] for k in fields])
    for name,result in effects.items():
        print(name,"net",result["full"]["point_wins"],"wins",[(k,round(result["full"][k]*100,3)) for k in ("delta","lo","hi")])
    for label,row in prefix.items(): print("Prefix",label,dict(row["strata"]["all"]))

if __name__=="__main__":
    main()
