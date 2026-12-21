"""Decompose measured scores by evaluation range and leave one game family out at a time."""
import argparse
import csv
import json
import math
import io
from pathlib import Path
from statistics import mean
from itertools import combinations
from collections import Counter

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads(name.read_bytes())


def records(name):
    with name.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def score(m,k):
    assert 0<=k<=m
    if m<=5:return 100*k/m
    return 10*min(5,k)+50*max(k-5,0)/(m-5)


def close(a,b):
    assert abs(a-b)<1.e-8,(a,b)


def csv_text(rows):
    f=io.StringIO(newline="")
    writer=csv.DictWriter(f,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff"+f.getvalue()).encode()


def compute(where,early=False):
    path=HERE/"first10.csv" if early else where/"levels.csv"
    data=read(HERE/"first10.json" if early else where/"results.json")
    models=data["stages"]
    all_rows=records(path)
    assert len(all_rows)==177
    source={r["key"]:r["source"] for r in all_rows}
    groups={r["key"]:r["family"] for r in records(HERE/"lineage.csv") if r["split"]=="test"}
    assert set(groups)==set(source)
    families=sorted(set(groups.values()))
    assert len(families)==25
    keys=list(source)
    lengths={r["key"]:int(r["m"]) for r in all_rows}
    max_k=10 if early else max(lengths.values())
    ranges=[(1,2),(3,5),(6,10)]
    if not early:ranges.append((11,max_k))
    name=lambda x:"k"+str(x[0])+"_"+str(x[1])
    tags=[name(x) for x in ranges]
    history={s:{} for s in models}
    counts={s:Counter() for s in models}
    for row in all_rows:
        key=row["key"]
        m=lengths[key]
        for s in models:
            wins=list(map(int,row[s+("_successes" if early else "_won")].split()))
            assert sorted(set(wins))==wins and all(0<k<=min(max_k,m) for k in wins)
            best=0
            item={}
            for start,end in ranges:
                chosen=[i for i in wins if start<=i<=end]
                improved=max(chosen+[best])
                field=name((start,end))
                gain=score(m,improved)-score(m,best)
                counts[s][field+"_wins"]+=len(chosen)
                counts[s][field+"_upgrades"]+=int(gain>0)
                item[field]=gain
                best=improved
            total=score(m,best)
            close(total,sum(item.values()))
            close(total,float(row[s+("_points_through_10" if early else "_points")]))
            item["points"]=total
            item["max_k"]=best
            item["first_skip"]=int(bool(best) and 1 not in wins)
            item["first_win"]=min(wins,default=0)
            item["whole"]=int(best==m)
            item["contiguous"]=next((k-1 for k in range(1,min(max_k,m)+1) if k not in wins),best)
            item["strict_score"]=score(m,item["contiguous"])
            history[s][key]=item
    entries=[]
    output={}
    for s,values in history.items():
        group=data["groups"][s]["all"] if early else data["groups"]["all"][s]
        highest=max(v["max_k"] for v in values.values())
        segments={tag:mean(z[tag] for z in values.values()) for tag in tags}
        total=mean(v["points"] for v in values.values())
        close(total,group["mean"])
        close(total,sum(segments.values()))
        assert sum(v["whole"] for v in values.values())==group["full"]
        if not early:close(mean(v["strict_score"] for v in values.values()),group["continuous_mean"])
        assert sum(counts[s][t+"_wins"] for t in tags)==group["successful_starts"]
        table={k:sum(z["max_k"]>=k for z in values.values()) for k in (1,2,3,5,7,10,11,15,20,30,50,100) if k<=max_k}
        output[s]=dict(mean=total,increments=segments,at_least=table,highest=highest,
             highest_levels=[k for k,v in values.items() if v["max_k"]==highest],
             latest_first=max(v["first_win"] for v in values.values()),
             rescue=[k for k,v in values.items() if v["first_skip"]],
             counts=counts[s],continuous=mean(v["strict_score"] for v in values.values()))
        for r,(start,end) in enumerate(ranges):
            t=tags[r]
            n=sum(max(0,min(end,m)-start+1) for m in lengths.values())
            bound=math.fsum(segments[tag] for tag in tags[:r+1])
            expected=data["windows"][s][end-1]["cumulative"] if early else data["windows"][str(end)][s+"_mean_through_k"]
            close(bound,expected)
            entries.append(dict(stage=s,start=start,end=end,attempts=n,wins=counts[s][t+"_wins"],
                upgraded_levels=counts[s][t+"_upgrades"],increment=segments[t],cumulative_mean=bound))
    contrasts={}
    summaries=[]
    for a,b in combinations(models,2):
        label=b+"-"+a
        base,updated=history[a],history[b]
        diffs={k:updated[k]["points"]-base[k]["points"] for k in keys}
        overall=mean(diffs.values())
        close(overall,data["comparisons"][label]["delta"] if early else data["comparisons"]["all"][label]["delta"])
        delta_by_window={t:mean(updated[k][t]-base[k][t] for k in keys) for t in tags}
        close(overall,sum(delta_by_window.values()))
        rows=[]
        for family in families:
            sample=[k for k in keys if groups[k]==family]
            counted=[diffs[k] for k in sample]
            left=[diffs[k] for k in keys if groups[k]!=family]
            row=dict(comparison=label,family=family,n=len(sample),official=sum(source[k]=="official" for k in sample),
                     improved=sum(d>0 for d in counted),declined=sum(d<0 for d in counted),
                     family_mean=mean(counted),contribution=math.fsum(counted)/len(keys),remaining=len(left),
                     mean_without_family=mean(left))
            close(row["contribution"]+len(left)*row["mean_without_family"]/len(keys),overall)
            rows.append(row)
        close(overall,sum(r["contribution"] for r in rows))
        summaries.extend(rows)
        def limited(op):
            point=op(rows,key=lambda r:r["mean_without_family"])
            return [point["family"],point["mean_without_family"]]
        contrasts[label]=dict(delta=overall,increments=delta_by_window,min_without=limited(min),max_without=limited(max),
            same_family_weight=mean(r["family_mean"] for r in rows),
            family_up=sum(r["family_mean"]>1.e-10 for r in rows),
            family_down=sum(r["family_mean"]< -1.e-10 for r in rows))
    return dict(stages=models,through=max_k,results=output,comparisons=contrasts),summaries,entries


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    p.add_argument("--early",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    path=HERE/"partial" if a.partial else HERE
    doc,rows,details=compute(path,a.early)
    data={"sensitivity.json":json.dumps(doc,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode(),
          "contributions.csv":csv_text(details)}
    if rows:data["families.csv"]=csv_text(rows)
    for name,content in data.items():
        dest=path/(("early-" if a.early else "")+name)
        if a.check:assert dest.read_bytes()==content or (name.endswith(".json") and read(dest)==json.loads(content)),dest
        else:dest.write_bytes(content)
    print("Verified range and family contrasts",doc["through"],len(rows),len(details))
    for name in ("sft-base","tuned-base","tuned-sft","rl-tuned","rl-repeat"):
        if name in doc["comparisons"]:print(name,doc["comparisons"][name])


if __name__=="__main__":main()
