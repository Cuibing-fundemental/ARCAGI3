"""Recheck training evidence without third-party dependencies."""
import argparse
import csv
import json
import re
import struct
import sys
import runpy
import gzip
import hashlib
from base64 import b64decode
from collections import Counter
from math import isclose
from statistics import mean,stdev
from pathlib import Path

HERE=Path(__file__).resolve().parent


def compact(x):
    return json.dumps(x,ensure_ascii=True,separators=(",",":")).encode("ascii")


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))


def points(m,k):
    assert 0<=k<=m and m>=1
    if min(5,m)==m:return 100*k/m
    return min(10*k,50)+max(0,k-5)*50/(m-5)


def same(a,b):
    assert isclose(float(a),float(b),rel_tol=0.,abs_tol=1.e-8),(a,b)


def feedback(report):
    folder=HERE
    detail=read(folder/"feedback.json")
    file=folder/"feedback.csv"
    assert digest(file.read_bytes())==detail["table_sha256"]
    records=read_rows(file)
    assert len(records)==1744
    best=Counter()
    orders=Counter()
    for item in records:
        key=item["key"]
        k,m,prior,n,w=(int(item[field]) for field in ("k","m","previous_best","replicas","wins"))
        assert 1<=k<=min(10,m) and n==6 and 0<=w<=n
        assert orders[key]+1==k and prior==best[key]
        orders[key]=k
        gain=(points(m,k)-points(m,prior))/10
        same(item["gain_if_solved"],gain)
        same(item["sum_abs_advantage"],2*gain*w*(n-w)/(n-1))
        if w:best[key]=k
        assert item["group"]==("failed" if w==0 else "saturated" if w==n else "mixed")
        assert 1<=int(item["distinct_first_rules"])<=int(item["first_rule_options"])<=3
        assert 1<=int(item["distinct_first_moves"])<=int(item["distinct_trajectories"])<=6
    assert len(orders)==234
    for source in ("all","official","custom"):
        for cohort in ("eligible","matched"):
            groups=[r for r in records if (source=="all" or r["source"]==source)
                and (cohort=="eligible" or int(r["m"])>=10)]
            for k,v in enumerate(detail[source][cohort],1):
                sub=[r for r in groups if int(r["k"])==k]
                if cohort=="matched":assert {r["key"] for r in sub}=={r["key"] for r in groups}
                assert len(sub)==v["groups"] and v["trials"]==6*len(sub) and v["k"]==k
                for flag in ("mixed","saturated","failed"):
                    assert v[flag]==sum(r["group"]==flag for r in sub)
                for field,entry in (("variable_rules","distinct_first_rules"),
                        ("variable_actions","distinct_first_moves"),("variable_trajectories","distinct_trajectories")):
                    assert v[field]==sum(int(r[entry])>1 for r in sub)
                assert v["variable_without_win"]==sum(int(r["distinct_trajectories"])>1 and r["wins"]=="0" for r in sub)
                assert v["wins"]==sum(int(r["wins"]) for r in sub)
                assert v["steps"]==sum(int(r["actions"]) for r in sub)
                same(v["mass"],sum(float(r["sum_abs_advantage"]) for r in sub))
                if cohort=="eligible" and source=="all":
                    x=report["rl"]["windows"][str(k)]
                    assert x["successes"]==v["wins"]
                    for name in ("groups","trials","steps","mixed"):assert x[name]==v[name]
    print("Verified training groups",len(records),"matched",detail["all"]["matched"][0]["groups"])


def lineage(report):
    data=read(HERE/"checked/lineage.json")
    target=HERE/"lineage.csv"
    assert digest(target.read_bytes())==data["table_sha256"]
    rows=read_rows(target)
    assert len(rows)==len({r["key"] for r in rows})==453
    assert all(int(r["through_10"])==min(int(r["m"]),10) for r in rows)
    assert all(int(r["matched"])==int(int(r["m"])>=10) for r in rows)
    assert set(data["intersection"].values())=={0}
    for split,expected in (("train",234),("dev",42),("test",177)):
        subset=[r for r in rows if r["split"]==split]
        assert len(subset)==expected
        for tag in ("all","official","custom"):
            sample=[r for r in subset if tag in ("all",r["source"])]
            vals=data["groups"][split][tag]
            assert len(sample)==vals["levels"] and len({r["family"] for r in sample})==vals["families"]
            for field in ("m","through_10","matched","move","rule","last_five","last_one","equivalent","skipped"):
                assert vals[field]==sum(int(r[field]) for r in sample)
            if split=="train":
                assert vals["m"]==vals["move"]+vals["skipped"]
            else:assert not vals["move"] and not vals["rule"]
    t=data["groups"]["train"]["all"]
    stats=report["sft"]["stats"]
    assert t["move"]==stats["actions"] and t["rule"]==stats["rules"] and t["skipped"]==stats["not_in_menu"]
    assert t["last_five"]==stats["close"] and t["last_one"]==stats["last"]
    assert t["through_10"]==report["rl"]["total"]["groups"]
    assert {(r["key"],r["source"],r["m"]) for r in rows if r["split"]=="test"}=={
        (r["key"],r["source"],r["m"]) for r in read_rows(HERE/"levels.csv")}
    print("Verified split and supervision counts",len(rows),t["move"]+t["rule"])


def training():
    report=read(HERE/"checked/training.json")
    lineage(report)
    feedback(report)
    total=report["rl"]["total"]
    assert total["groups"]==1744 and total["trials"]==10464 and total["batches"]==224
    assert 0<total["updates"]<=total["batches"]
    assert list(report["rl"]["windows"])==[str(x) for x in range(1,11)]
    for field,v in total.items():
        assert sum(x[field] for x in report["rl"]["windows"].values())==v
    for name in ("sft","rl"):
        adapter=report[name]["adapter"]
        assert adapter["trainable"]==10469376 and adapter["changed"]>0
        choice=adapter["selection"]
        candidates=choice["candidates"]
        index=max(range(len(candidates)),key=lambda i:(candidates[i]["validation"],-i))
        assert choice["choice"]==index and candidates[index]["sha256"]==choice["sha256"]
    print("Verified training ledger",total["updates"],"updates",total["successes"],"successful episodes")


def bonus_training():
    doc=read(HERE/"checked/bonus-training.json")
    cfg=doc["protocol"]
    assert cfg["maximum"]==2 and cfg["coefficient"]==.25
    assert cfg["comparison"]==read(HERE/"checked/training.json")["rl"]["adapter"]["selection"]["sha256"]
    regular=[r for r in read_rows(HERE/"feedback.csv") if int(r["k"])<=2]
    assert len(regular)==len(doc["groups"])==460
    m={r["key"]:int(r["m"]) for r in regular}
    best=Counter()
    stats=Counter()
    for old,r in zip(regular,doc["groups"],strict=True):
        name,k=r["key"],r["k"]
        assert old["key"]==name and int(old["k"])==k and r["prior"]==best[name]
        assert len(r["wins"])==len(r["support"])==len(r["advantages"])==6
        extra=(points(m[name],k)-points(m[name],best[name]))/10
        same(extra,r["extra"])
        rewards=[x*extra+.25*b for x,b in zip(r["wins"],r["support"],strict=True)]
        assert set(r["wins"])<={0,1} and all(0<=v<=1 for v in r["support"])
        for i,v in enumerate(r["advantages"]):
            same(v,(6*rewards[i]-sum(rewards))/5)
        if any(r["wins"]):best[name]=k
        mixed=len(set(r["wins"]))==2
        varied=max(r["support"])-min(r["support"])>1e-10
        active=max(rewards)-min(rewards)>1e-10
        stats.update(groups=1,episodes=6,mixed=int(mixed),support_varied=int(varied),wins=sum(r["wins"]),
            active=int(active),only_rule=int(active and not mixed),all_failed_active=int(active and not any(r["wins"])))
    assert all(doc["counts"][k]==v for k,v in stats.items())
    assert doc["counts"]["batches"]==59 and 0<doc["counts"]["updates"]<=59
    assert doc["adapter"]["changed"]>0 and doc["adapter"]["selection"]["tag"]=="through-2"
    print("Verified matched rule reward",dict(stats))


def credit_training():
    original=read(HERE/"checked/first-credit.json")
    analytic=original["groups"]
    measurement=read_rows(HERE/"feedback.csv")
    assert len(analytic)==len(measurement)==1744
    counters=Counter()
    for x,b in zip(analytic,measurement,strict=True):
        k=x["k"]
        assert x["key"]==b["key"] and k==int(b["k"])
        assert len(x["wins"])==len(x["continued"])==len(x["actions"])==6
        assert sum(x["wins"])==int(b["wins"])
        if k==1:assert x["wins"]==x["continued"]
        mixed=len(set(x["wins"]))>1
        extra=len(set(x["continued"]))>1 and not any(x["wins"])
        if k>=5:
            counters.update(groups=1,terminal_mixed=int(mixed),new_when_failed=int(extra))
    for k,v in counters.items():assert original["from_five"][k]==v
    print("Verified first-action diagnostic",dict(counters))
    file=HERE/"checked/credit-training.json"
    if not file.is_file():return
    doc=read(file)
    cfg=doc["protocol"]
    assert cfg["strength"]==.5 and cfg["continue_after"]==2 and cfg["checkpoints"]==[5,10]
    assert cfg["parent"]==read(HERE/"checked/training.json")["rl"]["adapter"]["selection"]["sha256"]
    refs=[r for r in measurement if int(r["k"])>2]
    assert len(refs)==len(doc["groups"])==1284
    best=Counter()
    for r in measurement:
        if int(r["k"])<=2 and int(r["wins"]):best[r["key"]]=int(r["k"])
    stats=Counter()
    for v,a in zip(doc["groups"],refs,strict=True):
        key=v["key"]
        assert v["k"]==int(a["k"]) and v["m"]==int(a["m"]) and key==a["key"]
        assert len(v["wins"])==len(v["advantages"])==6 and set(v["wins"])<={0,1}
        assert v["prior"]==best[key]
        mixed=len(set(v["wins"]))>1
        extra=len(set(v["continued"]))>1
        if any(v["wins"]):
            assert len(v["continued"])==0
            amt=(points(v["m"],v["k"])-points(v["m"],v["prior"]))/10
            values=[amt*u for u in v["wins"]]
            best[key]=v["k"]
        else:
            assert len(v["continued"])==6 and set(v["continued"])<={0,1}
            values=[.5*u for u in v["continued"]]
        for j,value in enumerate(v["advantages"]):same(value,(6*values[j]-sum(values))/5)
        stats.update(groups=1,episodes=6,wins=sum(v["wins"]),first_only=int(extra),mixed=int(mixed))
    assert all(doc["counts"][f]==z for f,z in stats.items())
    assert doc["counts"]["batches"]==len(doc["files"])==165 and doc["adapter"]["changed"]>0
    choice=doc["adapter"]["selection"]
    assert choice["choice"]==max(range(2),key=lambda j:(choice["candidates"][j]["validation"],-j))
    assert choice["sha256"]==choice["candidates"][choice["choice"]]["sha256"]
    print("Verified first-action training",dict(stats))


def training_streams(results):
    tags=("rl","seedb","seedc")
    schedule=None
    used=set()
    weights=set()
    metadata={}
    parent=read(HERE.parent/"runs/reach4/training/tuned/selection.json")["sha256"]
    for i,tag in enumerate(tags):
        if tag not in results["stages"]:continue
        f=HERE/f"checked/{tag}-stream.json"
        d=read(f)
        assert d["stage"]==tag and d["parent"]==parent and d["schedule_seed"]==4711
        assert d["sample_seed"]==4711+i*10000000 and len(d["batches"])==59
        assert d["verifier"]==digest((HERE.parent/"reach4_check_seeds.py").read_bytes())
        metadata[tag]=digest(f.read_bytes())
        root=HERE.parent/"runs/reach4/training"/tag
        log=read(root/"log.json")
        assert d["log"]==digest((root/"log.json").read_bytes())
        assert read(root/"protocol.json")["seed"]==d["sample_seed"]
        if tag!="rl":
            assert len(log)==59
            stream=read(root/"stream.json")
            assert stream["script"]==digest((HERE.parent/"reach4_seeds.py").read_bytes())
            assert stream["sample_seed"]==d["sample_seed"] and stream["train_through"]==2
        sel=read(root/"selection.json")
        assert sel==d["adapter"]["selection"] and sel["tag"]=="through-2"
        assert sel["sha256"] not in weights and d["adapter"]["changed"]>0
        assert sel["sha256"]==read(HERE.parent/"runs/reach4/jump"/tag/"test/protocol.json")["weights"][0]
        weights.add(sel["sha256"])
        sequence=[]
        best=Counter()
        counts=Counter()
        for g in d["groups"]:
            name,k,m,b,j=(g[x] for x in ("key","k","m","batch","within"))
            assert g["prior"]==best[name] and 1<=k<=2 and k<=m
            assert log[b-1]["k"]==k and log[b-1]["names"][j]==name
            sequence.append((name,m,k,b,j))
            start=d["sample_seed"]+b*10000+100*j
            assert g["first_seed"]==start and len(g["wins"])==len(g["advantages"])==6
            summ=sum(g["wins"])
            reward=(points(m,k)-points(m,best[name]))/10
            for rep,flag in enumerate(g["wins"]):
                assert flag in (0,1) and start+rep not in used
                used.add(start+rep)
                same(g["advantages"][rep],reward*(flag-(summ-flag)/5))
            counts.update(groups=1,episodes=6,wins=summ,mixed=int(0<summ<6))
            if summ:best[name]=k
        stats=d["summary"]
        assert counts["groups"]==460 and counts["episodes"]==2760
        assert all(counts[key]==stats[key] for key in counts)
        assert stats["batches"]==59 and stats["updates"]==sum(x["norm"]>0 for x in log[:59])
        assert stats["actions"]==sum(x["actions"] for x in log[:59])
        if schedule is None:schedule=sequence
        assert schedule==sequence
        print("Verified matched stream",tag,stats["wins"],stats["updates"])

    if len(weights)!=3:return
    metrics=results["extra"]["all"]["streams"]
    measured=[results["groups"]["all"][t]["mean"] for t in tags]
    assert metrics["scores"]==measured
    same(metrics["mean"],mean(measured))
    same(metrics["sd"],stdev(measured))
    same(metrics["paired"]["delta"],mean(measured)-results["groups"]["all"]["tuned"]["mean"])
    print("Verified sampling replicates",metrics["mean"],metrics["sd"])


def verify():
    results=read(HERE/"results.json")
    training()
    if "bonus" in results["stages"]:bonus_training()
    credit_training()
    training_streams(results)


if __name__=="__main__":verify()
