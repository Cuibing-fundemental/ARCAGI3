"""Aggregate the verified maximum handoff score by level, source and window."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from collections import Counter
from statistics import mean
from analyze import paired
from reach4_core import *
from reach4_verify import OUT
from reach4_metric import score


def table(path,data):
    with path.open("w",encoding="utf-8-sig",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def trusted(stage):
    root=HERE/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else ROOT/stage/"test"
    done=read_json(OUT/"checked"/(stage+"-test.json"))
    assert done["verifier"]==sha(HERE/"reach4_verify.py")
    assert all(sha(root/target)==sig for target,sig in done["hashes"].items())
    value=read_json(root/"summary.json")
    assert value["summary"]==done["summary"]
    rows=value["records"]
    assert [r["key"] for r in rows]==keys("test")
    assert value["summary"]==aggregate(rows)
    assert sum(r["m"] for r in rows)==5863
    return {r["key"]:r for r in rows}


def contrast(a,b,ids):
    diff=[a[x]["points"]-b[x]["points"] for x in ids]
    families=[LEVELS[x]["game"] for x in ids]
    v=paired(families,diff)
    v["gain"]=[name for name,d in zip(ids,diff) if d>0]
    v["loss"]=[name for name,d in zip(ids,diff) if d<0]
    v["same"]=sum(d==0. for d in diff)
    v["new_full"]=[name for name in ids if a[name]["full"]>b[name]["full"]]
    v["lost_full"]=[name for name in ids if a[name]["full"]<b[name]["full"]]
    v["continuous"]=paired(families,[a[x]["continuous_score"]-b[x]["continuous_score"] for x in ids])
    v["extra_wins"]=sum(len(a[x]["won"])-len(b[x]["won"]) for x in ids)
    by=Counter()
    for f,d in zip(families,diff):by[f]+=d/len(ids)
    v["by_family"]=dict(sorted(by.items(),key=lambda z:-z[1]))
    return v


def report(stages,out):
    matrix={a:trusted(a) for a in stages}
    ids=keys("test")
    scopes=dict(all=ids,official=[k for k in ids if LEVELS[k]["source"]=="official"],
                custom=[k for k in ids if LEVELS[k]["source"]=="custom"],
                short=[k for k in ids if len(LEVELS[k]["path"])<=5],
                medium=[k for k in ids if 5<len(LEVELS[k]["path"])<=10],
                long=[k for k in ids if len(LEVELS[k]["path"])>10])
    result=dict(stages=stages,groups={},comparisons={},windows={})
    for scope,subset in scopes.items():
        sub={}
        for a,states in matrix.items():
            rows=[states[k] for k in subset]
            d=aggregate(rows)["all"]
            d["first"]=sum(1 in r["won"] for r in rows)
            d["gap_winners"]=sum(bool(r["k"] and 1 not in r["won"]) for r in rows)
            d["monotone_gap"]=mean(r["points"]-r["continuous_score"] for r in rows)
            sub[a]=d
        result["groups"][scope]=sub
        result["comparisons"][scope]={a+"-"+b:contrast(matrix[a],matrix[b],subset)
                          for b,a in combinations(stages,2)}
    details=[]
    for name in ids:
        m=len(LEVELS[name]["path"])
        r=dict(key=name,source=LEVELS[name]["source"],family=LEVELS[name]["game"],m=m)
        for a in stages:
            value=matrix[a][name]
            for label in ("k","points","contiguous","continuous_score","nonmonotone","full"):
                r[a+"_"+label]=value[label]
            r[a+"_won"]=" ".join(map(str,value["won"]))
        details.append(r)
    out.mkdir(exist_ok=True,parents=True)
    table(out/"levels.csv",details)
    all_windows=[]
    level_windows=[]
    best={a:Counter() for a in stages}
    for k in range(1,max(r["m"] for r in details)+1):
        eligible=[x for x in ids if len(LEVELS[x]["path"])>=k]
        detail=dict(k=k,n=len(eligible),official=sum(LEVELS[x]["source"]=="official" for x in eligible))
        detail["custom"]=detail["n"]-detail["official"]
        for x in eligible:
            item=dict(k=k,key=x,source=LEVELS[x]["source"],m=len(LEVELS[x]["path"]),
                      prefix=len(LEVELS[x]["path"])-k)
            for a in stages:
                trial=matrix[a][x]["attempts"][k-1]
                assert trial[0]==k
                item[a+"_status"]=trial[1]
                item[a+"_steps"]=trial[2]
                item[a+"_won"]=int(trial[1]=="advance")
                if item[a+"_won"]:best[a][x]=k
            level_windows.append(item)
        for a,states in matrix.items():
            wins=[x for x in eligible if k in states[x]["won"]]
            detail[a+"_wins"]=len(wins)
            detail[a+"_official"]=sum(LEVELS[x]["source"]=="official" for x in wins)
            detail[a+"_custom"]=len(wins)-detail[a+"_official"]
            detail[a+"_mean_through_k"]=mean(score(states[x]["m"],best[a][x]) for x in ids)
        all_windows.append(detail)
    assert len(level_windows)==5863 and len(all_windows)==225
    table(out/"windows.csv",all_windows)
    table(out/"attempts.csv",level_windows)
    result["windows"]={str(r["k"]):r for r in all_windows}
    save(out/"results.json",result)
    for n in ("all","official","custom","short","medium","long"):
        print(n,[(a,round(d['mean'],4),d["positive"],d['full'],d['nonmonotone']) for a,d in result["groups"][n].items()])
    for key,d in result["comparisons"]["all"].items():
        print(key,"mean",round(d["delta"],4),"bounds",round(d["lo"],4),round(d["hi"],4),
              "better/worse",len(d["gain"]),len(d["loss"]),"p",round(d["p"],5))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stages",nargs="+",choices=("repeat",*STAGES,"bonus","credit","seedb","seedc"),default=["repeat",*STAGES])
    options=parser.parse_args()
    full=tuple(options.stages[:1+len(STAGES)])==("repeat",*STAGES)
    report(options.stages,OUT if full else OUT/"partial")
