"""Reconcile chronological forward-pass logs with every saved ascending evaluation layer."""
import argparse
import json
from collections import defaultdict,Counter
from statistics import mean
from reach4_verify import OUT
from reach4_core import ROOT,sha,LEVELS,keys,load,save,read_json
from reach4_analysis import table
from reach4_metric import score


def audit(logs,partial=False):
    dest=OUT/"partial" if partial else OUT
    summary=read_json(dest/"results.json")
    stages=[a for a in summary["stages"] if a!="repeat"]
    wanted=set(stages)
    timeline=defaultdict(list)
    ids=keys("test")
    evidence={}
    for name in logs:
        assert name.startswith("reach4_") and name.endswith(".log") and "/" not in name
        path=OUT/"tmp"/name
        evidence[name]=sha(path)
        previous={}
        for line_id,line in enumerate(path.read_text().splitlines(),1):
            if not line.startswith("Window "):continue
            d=json.loads(line[7:])
            s=d["stage"]
            if d["split"]!="test" or s not in wanted:continue
            if d["k"]==1:previous={}
            if not d["inputs"]:
                # Restoring layers after a process boundary performs no forward passes.
                previous=d
                continue
            assert d["k"]==len(timeline[s])+1,(name,d["k"],s,len(timeline[s]))
            assert d["n"]==sum(len(LEVELS[n]["path"])>=d["k"] for n in ids)
            assert d["through"]==225 and not d["graphs"]
            row=dict(stage=s,k=d["k"],eligible=d["n"],wins=d["wins"],starts=d["starts"],
                    lower_bound=d["lower_bound"],log=name,log_line=line_id,peak_gib=d["peak_gib"])
            for field in ("decisions","inputs","tokens","padded","batches","seconds"):
                row[field]=round(d[field]-previous.get(field,0),3)
                assert row[field]>=0,(s,d["k"],field)
            assert row["padded"]>=row["tokens"] and row["batches"]>0
            timeline[s].append(row)
            previous=d
    chronological=[]
    for s in stages:
        data=timeline[s]
        assert len(data)==225
        path=ROOT/s/"test"
        proto=read_json(path/"protocol.json")
        assert proto["stage"]==s and proto["model"]=="Qwen3.5-4B" and proto["order"]=="ascending"
        assert not proto["exact_graphs"]
        actual=read_json(path/"summary.json")
        starts=0
        best=Counter()
        for k,r in enumerate(data,1):
            layer=load(path/"parts"/f"{k:03}.json.gz")
            assert k==layer["k"]==r["k"]
            starts+=len(layer["results"])
            assert r["starts"]==starts
            assert r["eligible"]==len(layer["predictions"])
            assert r["decisions"]==r["eligible"]+sum(len(q["events"])-1 for q in layer["trials"])
            successes=[key for key,v in layer["results"].items() if v[0]=="advance"]
            assert r["wins"]==len(successes)==summary["windows"][str(k)][s+"_wins"]
            for n in successes:best[n]=k
            value=mean(score(len(LEVELS[n]["path"]),best[n]) for n in ids)
            assert abs(r["lower_bound"]-value)<=5.1e-7
            chronological.append(r)
        assert starts==5863 and sum(row["decisions"] for row in data)==actual["distinct_decisions"]
        print("Confirmed ordered inference",s,len(data),starts,round(sum(r["seconds"] for r in data),1),"seconds",
              sum(r["padded"] for r in data),"padded tokens",flush=True)
    table(dest/"order.csv",chronological)
    save(dest/"order.json",dict(logs=evidence,stages=stages,verified=len(chronological),verifier=sha(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("logs",nargs="+")
    p.add_argument("--partial",action="store_true")
    cfg=p.parse_args()
    audit(cfg.logs,cfg.partial)
