"""Aggregate outcomes, calculate paired family bootstrap intervals and audit denominators."""
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from world import HERE, DS, LEVELS, group, keys, read_json, save
import json, math, argparse, itertools, csv, hashlib

OUT=HERE/"results"
NBOOT=20000

def avg(values):
    values=list(values)
    return float(np.mean(values)) if values else None

def grouped(values):
    by=defaultdict(list)
    for key,val in values: by[key].append(val)
    return {k:avg(x) for k,x in by.items()}

def extract(path,split="test"):
    answers=read_json(path/"manual.json")["answers"]
    panels=sum(read_json(DS/"manuals.json").values(),[])
    outcomes=read_json(DS/f"transfer_{split}.json")
    assert {r["id"] for r in panels}==set(answers)
    rows=[]
    for p in panels:
        i=p["id"]
        c=answers[i]
        result=outcomes.get(i)
        row=dict(name=p["name"],kind=p["kind"],id=i,correct=c==p["y"],choice=c)
        if result:
            j=c//2
            row.update(n=result["n"],transfer=(1+(1-2*(c%2))*result["net"][j]/result["n"])/2,
                    stat=(1+(1-2*(p["y"]%2))*result["net"][p["y"]//2]/result["n"])/2,
                    ties=result["ties"][j]/result["n"])
        rows.append(row)
    return rows

def rule_summary(path,split="test"):
    data=extract(path,split)
    qfile=path/(split+"-rules.json")
    qs=read_json(qfile) if qfile.is_file() else []
    out={}
    for name in ("all","effect","object","goal"):
        rows=[r for r in data if name=="all" or r["kind"]==name]
        tests=[r for r in qs if name=="all" or r["kind"]==name]
        transfer=[r for r in rows if "transfer" in r]
        out[name]=dict(n=len(tests),exact=avg(r["choice"]==r["truth"] for r in tests),
            feature=avg(r["choice"]//2==r["truth"]//2 for r in tests),
            sign=avg(r["choice"]%2==r["truth"]%2 for r in tests),
            sign_given_feature=avg(r["choice"]==r["truth"] for r in tests if r["choice"]//2==r["truth"]//2),
            n_manual=len(rows),manual=avg(r["correct"] for r in rows),n_transfer=len(transfer),
            transfer=avg(r["transfer"] for r in transfer),direct=avg(r["stat"] for r in transfer),
            ties=avg(r["ties"] for r in transfer))
    return out

def action_summary(rows):
    counts=dict(n=len(rows),hit=sum(r["correct"] for r in rows))
    for label,subset,field in [
        ("accuracy",rows,"correct"),("exact",rows,"exact"),("covered",rows,"covered"),
        ("first",[r for r in rows if r["t"]==0],"correct"),
        ("last",[r for r in rows if r["last"]],"correct"),
        ("conditional",[r for r in rows if r["covered"]],"correct"),
        ("switch",[r for r in rows if r["switch"]],"correct"),
        ("button",[r for r in rows if not r["click"]],"correct"),
        ("click_recall",[r for r in rows if r["click"]],"clicked"),
        ("click_precision",[r for r in rows if r["clicked"]],"click"),
        ("click",[r for r in rows if r["click"]],"correct"),
        ("click_given_covered",[r for r in rows if r["click"] and r["covered"]],"correct"),
        ("click_on_mixed",[r for r in rows if r["click"] and any(c in "UDLRSZ" for c in r["options"])],"correct"),
        ("recall_on_mixed",[r for r in rows if r["click"] and any(c in "UDLRSZ" for c in r["options"])],"clicked"),
        ("repeat",[r for r in rows if r["t"] and not r["switch"]],"correct")]:
        counts[label]=avg(r[field] for r in subset)
        counts[label+"_n"]=len(subset)
    pairs=[(a,b) for a,b in zip(rows,rows[1:]) if b["key"]==a["key"] and b["t"]==a["t"]+1 and b["switch"]]
    counts["pairs_n"]=len(pairs)
    counts["pairs"]=avg(a["correct"] and b["correct"] for a,b in pairs)
    counts["family"]=avg(grouped((r["key"].split("-")[0],r["correct"]) for r in rows).values())
    return counts

def summarize(folder):
    from play import summary
    out={}
    for name in ("full","tail1","tail3","tail5"):
        p=folder/f"test-{name}.json"
        if p.exists():
            rows=read_json(p)
            assert len(rows)==len(keys("test")) and {r["key"] for r in rows}==set(keys("test"))
            out[name]=summary(rows)
            if name=="full":
                lens=defaultdict(list)
                for r in rows:
                    n=len(LEVELS[r["key"]]["path"])
                    lens["short" if n<=5 else "medium" if n<=15 else "long"].append(r)
                out["lengths"]={k:summary(v)["all"] for k,v in lens.items()}
                if (DS/"oracle.json").exists():
                    obs=read_json(DS/"oracle.json")
                    valid={r["key"] for r in obs if r["won"]}
                    out["oracle_strata"]={str(z):summary([r for r in rows if (r["key"] in valid)==z])["all"] for z in (True,False)}
    if (folder/"manual.json").exists():
        out["rules"]=rule_summary(folder)
    if (folder/"test-actions.json").exists():
        a=read_json(folder/"test-actions.json")
        assert len(a)==5863
        out["actions"]={s:action_summary([r for r in a if s=="all" or LEVELS[r["key"]]["source"]==s])
                         for s in ("all","custom","official")}
    if (folder/"train-easy.json").exists():
        out["easy"]=summary(read_json(folder/"train-easy.json"))
    if (folder/"training.json").exists() and folder.name=="rl":
        log=read_json(folder/"training.json")
        out["rl"]={}
        for phase in ("suffix","reset"):
            recs=[r for r in log if r["phase"]==phase]
            out["rl"][phase]=dict(groups=sum(len(r["per_group"]) for r in recs),informative=sum(len(r["effective"]) for r in recs),
                wins=sum(r["success"] for r in recs),n=sum(r["trajectories"] for r in recs),
                moves=sum(r["moves"] for r in recs),grad_moves=sum(r["grad_moves"] for r in recs),
                updates=sum(bool(r["effective"]) for r in recs),max_drift=max((r.get("max_logp_drift",0) for r in recs),default=0))
    return out

def paired(families,differences,seed=8471):
    names=sorted(set(families))
    mapping={k:i for i,k in enumerate(names)}
    group_ids=[mapping[k] for k in families]
    n=np.bincount(group_ids)
    d=np.bincount(group_ids,weights=np.array(differences,dtype=float))
    rng=np.random.default_rng(seed)
    take=rng.integers(0,len(names),size=(NBOOT,len(names)))
    boot=d[take].sum(1)/n[take].sum(1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    nonzero=d[np.abs(d)>1e-12]
    if len(nonzero)<=16:
        p=avg(abs(float(np.dot(signs,nonzero)))>=abs(d.sum())-1e-9 for signs in itertools.product((-1,1),repeat=len(nonzero)))
    else:
        signs=rng.choice([-1,1],size=(NBOOT,len(names)))
        p=float((1+sum(np.abs(signs@d)>=abs(d.sum())-1e-9))/(NBOOT+1))
    return dict(n=len(differences),families=len(names),delta=float(d.sum()/n.sum()),lo=float(lo),hi=float(hi),
                p=p,up=int((d>1e-12).sum()),down=int((d< -1e-12).sum()))

def measurements(path):
    metrics={}
    for name in ("full","tail1","tail3","tail5"):
        p=path/f"test-{name}.json"
        if p.exists():
            for r in read_json(p):
                k=r["key"]
                metrics.setdefault(name,{})[k]=(k.split("-")[0],int(r["status"]=="advance"))
                if name=="full":
                    metrics.setdefault(LEVELS[k]["source"],{})[k]=(k.split("-")[0],int(r["status"]=="advance"))
    if (path/"manual.json").exists():
        metrics["transfer"]={r["id"]:(r["name"].split("-")[1],r["transfer"]) for r in extract(path) if "transfer" in r}
    if (path/"test-rules.json").exists():
        metrics["rule"]={i:(r["name"].split("-")[1],int(r["choice"]==r["truth"])) for i,r in enumerate(read_json(path/"test-rules.json"))}
    if (path/"test-actions.json").exists():
        rows=read_json(path/"test-actions.json")
        for q in ("action","switch","click","last"):
            metrics[q]={(r["key"],r["t"]):(r["key"].split("-")[0],int(r["correct"])) for r in rows if q=="action" or r[q]}
    return metrics

def compare(paths,weights):
    inputs=[measurements(p) for p in paths]
    result={}
    for field in sorted(set.intersection(*(set(m) for m in inputs))):
        idx=inputs[0][field]
        assert all(m[field].keys()==idx.keys() for m in inputs)
        diffs=[sum(c*m[field][k][1] for c,m in zip(weights,inputs)) for k in idx]
        stats=paired([idx[k][0] for k in idx],diffs)
        if len(inputs)==2 and field in ("full","official","custom","tail1","tail3","tail5"):
            stats.update(gained=[k for k,v in zip(idx,diffs) if v>0],
                         lost=[k for k,v in zip(idx,diffs) if v<0])
        result[field]=stats
    return result

def main():
    roots=HERE/"runs"
    studies=sorted(p for p in roots.iterdir() if p.is_dir() and p.name!="controls")
    versions={name:roots/"controls"/name for name in ("random","nearest")}
    for study in studies:
        for stage in ("base","sft","rl"):
            if (study/stage/"test-full.json").is_file(): versions[study.name+"-"+stage]=study/stage
    aggregate={tag:summarize(p) for tag,p in versions.items()}
    save(OUT/"summary.json",aggregate)
    for tag,o in aggregate.items():
        print(tag,[(k,o[k]["all"]["wins"]) for k in ("full","tail1","tail3","tail5") if k in o],
              "rule",o.get("rules",{}).get("all",{}),"action",o.get("actions",{}).get("all",{}).get("accuracy"),flush=True)
    comps={}
    for study in studies:
        for a,b in (("sft","base"),("rl","sft"),("rl","base"),("sft","nearest"),("rl","nearest")):
            tags=[study.name+"-"+q if q!="nearest" else q for q in [a,b]]
            if all(t in versions for t in tags):
                comps[study.name+"-"+a+"-vs-"+b]=compare([versions[t] for t in tags],[1,-1])
    if "main9-rl" in versions and "main4-rl" in versions:
        for q in ("base","sft","rl"):
            comps["9B-vs-4B-"+q]=compare([versions["main"+sz+"-"+q] for sz in ["9","4"]],[1,-1])
        comps["difference-in-gains"]=compare([versions["main"+sz+"-"+q] for sz in ["9","4"] for q in ("rl","sft")],[1,-1,-1,1])
    save(OUT/"comparisons.json",comps)
    with (OUT/"levels.csv").open("w",newline="") as f:
        w=csv.writer(f)
        cols=["key","source","budget","reference_steps"]
        data={k:[] for k in keys("test")}
        for tag,p in versions.items():
            for name in ("full","tail1","tail3","tail5"):
                file=p/("test-"+name+".json")
                if not file.exists(): continue
                cols.extend([f"{tag}_{name}_{e}" for e in ("won","moves")])
                for r in read_json(file):
                    data[r["key"]].extend([int(r["status"]=="advance"),len(r["steps"])])
        w.writerow(cols)
        for k,v in data.items():
            assert len(v)+4==len(cols)
            w.writerow([k,LEVELS[k]["source"],LEVELS[k]["budget"],len(LEVELS[k]["path"])]+v)
if __name__=="__main__":
    main()
