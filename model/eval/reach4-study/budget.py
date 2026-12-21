"""Counterfactual early stopping on recorded deterministic histories. No new model attempts."""
import argparse
import csv
import io
import json
from pathlib import Path
from math import isclose
from statistics import mean

HERE=Path(__file__).resolve().parent


def points(m,k):
    if m<=5:return 100*k/m
    if k<=5:return 10*k
    return 50+50*(k-5)/(m-5)


def read(folder,stage):
    root=HERE.parent
    path=root/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else root/"runs/reach4"/stage/"test"
    doc=json.loads((path/"summary.json").read_bytes())
    checked=json.loads((HERE/"checked"/(stage+"-test.json")).read_bytes())
    assert doc["summary"]==checked["summary"] and doc["parts"]==225
    return doc


def replay(records,rule,limit):
    starts=steps=fresh=0
    items=[]
    for r in records:
        m=r["m"]
        bad=k=0
        assert len(r["attempts"])==m
        for i,(b,status,n,first) in enumerate(r["attempts"],1):
            assert i==b and 1<=n<=b and m-b<=first<=m
            starts+=1
            steps+=n
            fresh+=n if first==m-b else 1
            if status=="advance":
                k=b
                bad=0
            else:bad+=1
            if rule=="failures" and bad==limit:break
            if rule=="cap" and b==limit:break
        assert k<=r["k"]
        if rule=="failures" and limit==1:assert k==r["contiguous"]
        items.append(dict(upper_m=m,last=b,observed=k,gold=r["k"],points=points(m,k),lost=points(m,r["k"])-points(m,k)))
    return dict(starts=starts,model_steps=steps,decisions=fresh,
        mean=mean(i["points"] for i in items),below_full_score=sum(i["lost"]>0 for i in items),
        mean_loss=mean(i["lost"] for i in items),full_wins_observed=sum(i["observed"]==i["upper_m"] for i in items),
        openings_tested=sum(i["last"]==i["upper_m"] for i in items))


def run(check=False,partial=False):
    folder=HERE/"partial" if partial else HERE
    summary=json.loads((folder/"results.json").read_bytes())
    times={}
    if not partial:
        with (folder/"order.csv").open(encoding="utf-8-sig",newline="") as h:
            for row in csv.DictReader(h):
                times.setdefault(row["stage"],[]).append(float(row["seconds"]))
        assert all(len(x)==225 for x in times.values())
    rows=[]
    variants=[("failures",j) for j in (1,2,3,5,10)]+[("cap",j) for j in (3,5,7,10,15,20,30,50,100)]+[("all",225)]
    for stage in summary["stages"]:
        doc=read(folder,stage)
        overall=summary["groups"]["all"][stage]
        assert len(doc["records"])==177
        assert all(overall[t]==v for t,v in doc["summary"]["all"].items())
        for rule,limit in variants:
            r=replay(doc["records"],rule,limit)
            if rule=="all":
                assert r["starts"]==5863 and r["model_steps"]==doc["logical_decisions"]
                assert r["decisions"]==doc["distinct_decisions"]
                assert r["openings_tested"]==177 and r["below_full_score"]==0
                assert isclose(r["mean"],overall["mean"])
            if rule=="failures" and limit==1:assert isclose(r["mean"],overall["continuous_mean"])
            if rule=="cap":assert isclose(r["mean"],summary["windows"][str(limit)][stage+"_mean_through_k"])
            seconds=""
            if rule!="failures" and stage in times:seconds=round(sum(times[stage][:limit]),3)
            fraction=r["decisions"]/doc["distinct_decisions"]
            rows.append(dict(stage=stage,rule=rule,limit=limit,**r,decision_share=fraction,
                             recorded_seconds=seconds))
    out=io.StringIO(newline="")
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path=folder/"budget.csv"
    encoded=out.getvalue().encode("utf-8-sig")
    if check:assert path.read_bytes()==encoded
    else:path.write_bytes(encoded)
    print("Verified stopping budgets",len(rows),"scenarios")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    run(a.check,a.partial)
