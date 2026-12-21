"""Describe training feedback on all starts and on the same long levels at every k."""
import csv
import json
from collections import Counter
from statistics import mean
from pathlib import Path
from reach4_core import HERE, LEVELS, keys, load, read_json, save, sha
from reach4_learning import TRAIN, REPLICAS, MAX_K, curriculum, credit

OUT=HERE/"reach4-study"


def rows():
    for i,(k,names) in enumerate(curriculum(),1):
        info=load(TRAIN/"rl/rollouts"/f"{i:03}.json.gz")
        assert len(info["traces"])==REPLICAS*len(names)
        for j,(key,group) in enumerate(zip(names,info["groups"],strict=True)):
            assert key==group["key"] and k==group["k"]
            level=LEVELS[key]
            m=len(level["path"])
            traces=info["traces"][j*REPLICAS:(j+1)*REPLICAS]
            solved=[int(t["status"]=="advance") for t in traces]
            won=sum(solved)
            assert won==group["wins"] and all(t["key"]==key and t["k"]==k for t in traces)
            first=[t["events"][0] for t in traces]
            assert len(set(v[2] for v in first))==1
            moves=[v[0] for v in first]
            rules=[v[1] for v in first]
            words=[json.dumps(a,sort_keys=True,separators=(",",":")) for a in moves]
            bonus,advantages=credit(m,k,group["prior"],solved)
            assert bonus==group["extra"] and advantages==group["advantages"]
            labels=("failed","mixed","saturated")
            case=labels[int(won>0)+int(won==REPLICAS)]
            yield dict(index=i,key=key,source=level["source"],family=level["game"],m=m,k=k,
                previous_best=group["prior"],gain_if_solved=bonus,replicas=REPLICAS,wins=won,
                group=case,distinct_first_rules=len(set(rules)),first_rule_options=len(first[0][5]),
                distinct_first_moves=len(set(words)),distinct_trajectories=len({
                    json.dumps([e[0] for e in t["events"]],sort_keys=True,separators=(",",":"))
                    for t in traces}),actions=sum(len(t["events"]) for t in traces),
                sum_abs_advantage=sum(abs(a) for a in advantages))


def overview(people):
    domains={}
    for source in ("all","official","custom"):
        work=[r for r in people if source=="all" or r["source"]==source]
        assert {r["key"] for r in work}=={key for key in keys("train")
            if source=="all" or LEVELS[key]["source"]==source}
        fixed={r["key"] for r in work if r["m"]>=MAX_K}
        tables={}
        for cohort in ("eligible","matched"):
            by_k=[]
            for k in range(1,MAX_K+1):
                subset=[r for r in work if r["k"]==k and (cohort=="eligible" or r["key"] in fixed)]
                assert len(set(r["key"] for r in subset))==len(subset)
                if cohort=="matched":
                    assert set(r["key"] for r in subset)==fixed
                n=len(subset)
                outcomes=Counter(r["group"] for r in subset)
                by_k.append(dict(k=k,groups=n,trials=n*REPLICAS,wins=sum(r["wins"] for r in subset),
                    failed=outcomes["failed"],saturated=outcomes["saturated"],mixed=outcomes["mixed"],
                    variable_rules=sum(r["distinct_first_rules"]>1 for r in subset),
                    variable_actions=sum(r["distinct_first_moves"]>1 for r in subset),
                    variable_trajectories=sum(r["distinct_trajectories"]>1 for r in subset),
                    steps=sum(r["actions"] for r in subset),
                    mass=sum(r["sum_abs_advantage"] for r in subset),
                    variable_without_win=sum(r["distinct_trajectories"]>1 and r["wins"]==0 for r in subset)))
            tables[cohort]=by_k
        domains[source]=tables
    return domains


def run():
    data=list(rows())
    assert len(data)==1744 and sum(r["replicas"] for r in data)==10464
    assert len(set((r["key"],r["k"]) for r in data))==len(data)
    for r in data:
        assert (r["group"]=="mixed")==bool(r["sum_abs_advantage"])
        assert 0<r["distinct_first_rules"]<=r["first_rule_options"]
        assert 0<r["distinct_first_moves"]<=r["distinct_trajectories"]<=r["replicas"]
        if r["group"]=="mixed":assert r["distinct_trajectories"]>1
    result=overview(data)
    dest=OUT/"feedback.csv"
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    info=read_json(OUT/"checked/training.json")["rl"]["windows"]
    for row in result["all"]["eligible"]:
        reference=info[str(row["k"])]
        for field in ("groups","trials","mixed","steps"):
            assert reference[field]==row[field]
        assert reference["successes"]==row["wins"]
    result["table_sha256"]=sha(dest)
    save(OUT/"feedback.json",result)
    for tag,table in result["all"].items():
        print(tag)
        for row in table:
            print(*(row[f] for f in ("k","groups","wins","mixed","saturated","failed",
                "variable_trajectories","variable_without_win","variable_actions","variable_rules")))


if __name__=="__main__":run()
