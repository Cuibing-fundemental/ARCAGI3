"""Create matched, audit-ready summaries of the adaptive 1 / +5 / +1 search."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import combinations
from statistics import mean,stdev
from pathlib import Path
from math import isclose
import csv
import json
from analyze import paired
from reach4_jump import OUT,ARMS,LEVELS,keys,sha,read_json,save,load,score
from reach4_jump_check import CHECKED
from reach4_history import History
from last_reward import independent_counts,condition,effects,parse
from perception import action_text
from reach4_diagnostics import get_grid
from reach4_analysis import table

REPORT=CHECKED.parent
WINDOWS=(1,2,3,4,5,6,7,8,9,10,11,15,16,20,21,25,26,30)
FOCUS=(1,3,5,7,10)


def trusted(stage,split="test"):
    root=OUT/stage/split
    verified=read_json(CHECKED/f"{stage}-{split}.json")
    assert verified["verifier"]==sha(Path(__file__).with_name("reach4_jump_check.py"))
    for file,sig in verified["files"].items():assert sha(root/file)==sig
    return read_json(root/"summary.json"),load(root/"rollouts.json.gz")


def summarize(records,ids):
    rows=[records[n] for n in ids]
    count=sum(len(r["trace"]) for r in rows)
    return dict(n=len(rows),mean=mean(x["points"] for x in rows),avg_k=mean(x["k"] for x in rows),
        positive=sum(r["k"]>0 for r in rows),full=sum(r["m"]==r["k"] for r in rows),
        fifty=sum(r["points"]>=50 for r in rows),max_k=max(x["k"] for x in rows),
        max_probe=max(i[0] for r in rows for i in r["trace"]),queries=count,
        eligible=sum(x["m"] for x in rows),observed_wins=sum(len(x["tested_wins"]) for x in rows),
        openings=sum(any(k==r["m"] for k,p,w in r["trace"]) for r in rows),
        implied_wins=sum(x["k"]-len(x["tested_wins"]) for x in rows),
        hist={str(k):n for k,n in sorted(Counter(x["k"] for x in rows).items())},
        independent=[n for n in ids if records[n]["m"]==records[n]["k"]])


def windows(stage,ledger,ids,scope):
    rows=[]
    for k in range(1,max(ledger[n]["m"] for n in ids)+1):
        subset=[ledger[n] for n in ids if ledger[n]["m"]>=k]
        direct=[r["key"] for r in subset if k in r["tested_wins"]]
        inferred=[r["key"] for r in subset if r["k"]>=k and k not in r["tested_wins"]]
        failures=[r["key"] for r in subset if any(j==k and not ok for j,_,ok in r["trace"])]
        untested=len(subset)-len(direct)-len(inferred)-len(failures)
        assert untested>=0
        rows.append(dict(stage=stage,group=scope,k=k,n=len(subset),reached=len(direct)+len(inferred),
            queried=len(direct)+len(failures),observed_wins=len(direct),assumed_wins=len(inferred),
            observed_failures=len(failures),untested_above=untested,
            won_names=" ".join(direct),assumed_names=" ".join(inferred),failed_names=" ".join(failures)))
    return rows


def difference(after,before,ids):
    diff=[after[n]["points"]-before[n]["points"] for n in ids]
    stats=paired([LEVELS[n]["game"] for n in ids],diff)
    stats["gain"]=[n for n,d in zip(ids,diff) if d>0]
    stats["loss"]=[n for n,d in zip(ids,diff) if d<0]
    stats["same"]=diff.count(0)
    stats["new_full"]=[n for n in ids if after[n]["k"]==after[n]["m"] and before[n]["k"]<after[n]["m"]]
    stats["lost_full"]=[n for n in ids if before[n]["k"]==before[n]["m"] and after[n]["k"]<before[n]["m"]]
    stats["by_window"]={}
    for k in FOCUS:
        right={n for n in ids if after[n]["k"]>=k}
        left={n for n in ids if before[n]["k"]>=k}
        stats["by_window"][str(k)]=dict(gains=sorted(right-left),losses=sorted(left-right),shared=len(right&left))
    stats["contributions"]={}
    for a,b in ((0,2),(2,5),(5,10),(10,225)):
        def gain(r):return score(r["m"],min(b,r["k"]))-score(r["m"],min(a,r["k"]))
        stats["contributions"][str(b)]=mean(gain(after[n])-gain(before[n]) for n in ids)
    assert isclose(sum(stats["contributions"].values()),stats["delta"],abs_tol=1e-8)
    return stats


def one_step_labels(raw,observations):
    labels={}
    for key,target in raw["bases"].items():
        hist=History()
        bank=independent_counts(key,"train")
        grid=get_grid(raw["images"],target["frames"][0])
        for i,a in enumerate(target["actions"]):
            after=get_grid(raw["images"],target["frames"][i+1])
            hist.update(grid,a,after)
            grid=after
        sentences=hist.rules()[1]
        support=[]
        for sentence in sentences:
            row=parse(sentence)
            if row is None:
                support.append(0.)
                continue
            tag,color,effect=row
            hits=hist.hits[tag][color,effect]
            assert hits>0 and hist.by_trigger[tag]>=hits
            support.append(hits/hist.by_trigger[tag]*bank[row]/bank[tag] if bank[tag]>=2 else 0.)
        labels[key]=(sentences,support)
    return labels


def extract(stage,raw,ledger,refs):
    rows=[]
    choices=[]
    for position,t in enumerate(raw["trials"],1):
        key=t["key"]
        k=t["k"]
        goal=LEVELS[key]["path"]
        m=len(goal)
        events=t["events"]
        won=t["status"]=="advance"
        token=events[0]
        row=dict(stage=stage,key=key,m=m,source=LEVELS[key]["source"],family=LEVELS[key]["game"],
            sequence=position,round=t["round"],phase=t["phase"],k=k,prefix=m-k,
            status=t["status"],won=int(won),steps=len(events),saved=k-len(events) if won else "",
            best=int(won and k==ledger[key]["k"]),first=token[0],target=goal[-k],
            exact=int(token[0]==goal[-k]),switch=int(goal[-k-1]!=goal[-k]) if m>k else "",
            actions=" ".join(action_text(ev[0]) for ev in events),
            sentence=token[1] if stage!="repeat" else "",choices=len(token[4]) if stage!="repeat" else 0)
        rows.append(row)
        if k==1:
            texts,values=refs[key]
            assert texts[token[4].index(max(token[4]))]==token[1]
            value=values[texts.index(token[1])]
            scored=stage!="repeat" and len(texts)>1 and max(values)>min(values)
            row2=dict(stage=stage,key=key,m=m,source=row["source"],family=row["family"],
                 previous=goal[-2] if m>1 else "",target=goal[-1],first=token[0],
                 won=int(won),exact=row["exact"],switch=row["switch"],sentence=row["sentence"],
                 count=row["choices"],scored=int(scored),support=value if scored else "",
                 best_supported=int(value==max(values)) if scored else "")
            choices.append(row2)
    assert len(choices)==177
    return rows,choices


def actions(rows):
    judged=[r for r in rows if r["scored"]]
    switch=[r for r in rows if r["switch"]==1]
    stay=[r for r in rows if r["switch"]==0]
    return dict(n=len(rows),won=sum(r["won"] for r in rows),exact=sum(r["exact"] for r in rows),
                rule_n=len(judged),rule_hits=sum(r["best_supported"] for r in judged),
                support=mean(r["support"] for r in judged) if judged else None,
                switch_n=len(switch),switch_wins=sum(r["won"] for r in switch),
                stay_n=len(stay),stay_wins=sum(r["won"] for r in stay))

def contrasts(ledgers,ids):
    data={}
    families=[LEVELS[x]["game"] for x in ids]
    if all(x in ledgers for x in ("tuned","rl_rule","rl_move","rl")):
        vectors=[[ledgers[a][n]["points"] for a in ("tuned","rl_rule","rl_move","rl")] for n in ids]
        data["cross"]={}
        for name,coeff in {"rule":(-.5,.5,-.5,.5),"move":(-.5,-.5,.5,.5),
                           "joint":(-1.,0.,0.,1.),"interaction":(1.,-1.,-1.,1.)}.items():
            values=[sum(x*y for x,y in zip(coeff,r)) for r in vectors]
            data["cross"][name]=paired(families,values)
        x=data["cross"]
        assert isclose(x["joint"]["delta"],x["rule"]["delta"]+x["move"]["delta"],abs_tol=1.e-9)
    if all(x in ledgers for x in ("tuned","rl","seedb","seedc")):
        group=("rl","seedb","seedc")
        by_level=[[ledgers[a][n]["points"] for a in group] for n in ids]
        differences=[mean(r)-ledgers["tuned"][n]["points"] for n,r in zip(ids,by_level)]
        scores=[mean(s) for s in zip(*by_level)]
        data["streams"]=dict(arms=group,scores=scores,mean=mean(scores),sd=stdev(scores),
             all_up=sum(min(r)>ledgers["tuned"][n]["points"] for n,r in zip(ids,by_level)),
             all_down=sum(max(r)<ledgers["tuned"][n]["points"] for n,r in zip(ids,by_level)),
             paired=paired(families,differences))
    return data


def run(stages):
    ids=keys("test")
    assert len(ids)==177 and len(stages)==len(set(stages))
    ref=None
    base=None
    probes=[]
    caps=[]
    labels=[]
    sources={src:[k for k in ids if src=="all" or LEVELS[k]["source"]==src] for src in ("all","official","custom")}
    groups={s:{} for s in sources}
    sub={s:{} for s in sources}
    index={n:dict(key=n,family=LEVELS[n]["game"],source=LEVELS[n]["source"],m=len(LEVELS[n]["path"])) for n in ids}
    books={}
    files={}
    for stage in stages:
        raw,episode=trusted(stage)
        if base is None:
            base=episode["bases"]
            ref=one_step_labels(episode,ids)
        assert episode["bases"]==base
        files[stage]=sha(CHECKED/f"{stage}-test.json")
        ledger={r["key"]:r for r in raw["records"]}
        assert list(ledger)==ids
        books[stage]=ledger
        rows,targets=extract(stage,episode,ledger,ref)
        labels+=targets
        probes+=rows
        for n in ids:
            r=ledger[n]
            entry=index[n]
            entry[stage+"_k"]=r["k"]
            entry[stage+"_points"]=r["points"]
            entry[stage+"_trace"]=" ".join(str(k)+("+" if ok else "-") for k,p,ok in r["trace"])
            entry[stage+"_assumed"]=" ".join(str(k) for k in range(1,r["k"]+1) if k not in r["tested_wins"])
        for src,names in sources.items():
            part=summarize(ledger,names)
            groups[src][stage]=part
            sub[src][stage]=actions([r for r in targets if r["key"] in names])
            caps+=windows(stage,ledger,names,src)
            part["steps"]=sum(x["steps"] for x in rows if x["key"] in names)
            if src=="all":
                assert part["mean"]==raw["mean"] and part["positive"]==raw["positive"]
                assert part["queries"]==raw["starts"] and part["full"]==raw["full"]
                assert part["steps"]==raw["steps"] and part["observed_wins"]==raw["wins"]
                part["seconds"]=raw["rounds"][-1]["seconds"]
        print("Measured",stage,round(raw["mean"],5),raw["positive"],raw["full"],raw["starts"],
              round(raw["rounds"][-1]["seconds"],2),flush=True)
    delta={}
    supplements={}
    for src,names in sources.items():
        delta[src]={}
        for a,b in combinations(stages,2):
            delta[src][b+"-"+a]=difference(books[b],books[a],names)
        supplements[src]=contrasts(books,names)
    selected=("sft-base","old-sft","tuned-sft","rl-tuned","rl-base","rl-repeat","bonus-rl","credit-rl","seedb-tuned","seedc-tuned")
    for name in selected:
        if name in delta["all"]:
            p=delta["all"][name]
            print("Pair",name,*(round(p[v],4) for v in ("delta","lo","hi")),len(p["gain"]),len(p["loss"]),
                  p["new_full"],p["lost_full"],flush=True)
    table(REPORT/"levels.csv",list(index.values()))
    table(REPORT/"windows.csv",caps)
    table(REPORT/"queries.csv",probes)
    table(REPORT/"first.csv",labels)
    outputs={k:sha(REPORT/k) for k in ("levels.csv","windows.csv","queries.csv","first.csv")}
    save(REPORT/"results.json",dict(stages=stages,groups=groups,diagnostics=sub,
          comparisons=delta,extra=supplements,checks=files,outputs=outputs,analyzer=sha(Path(__file__))))
    print("Adaptive study ready",len(probes),"measured queries",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--stages",choices=ARMS,nargs="+",default=ARMS)
    run(p.parse_args().stages)
