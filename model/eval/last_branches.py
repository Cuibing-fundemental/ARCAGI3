"""Build offline, one-step native interventions on fixed held-out handoff states."""
import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from last_history import snapshot
from last_plan import check_inputs, sha, WINDOWS
from last_verify import OUT, DS, read_json, save, keys, LEVELS, Episode, digest, action_condition, holds, EFFECTS

FILE=OUT/"checked"/"starting-actions.json"


def compute(job):
    key,k,t,opts,expected=job
    # The adapter starts afresh for each action, including clicks on the same color.
    # This avoids sharing a mutable engine or inferring one branch from another.
    assert LEVELS[key]["split"]=="test" and t>0 and 5<=k<=10
    result=dict(key=key,window=k,prefix=t,start=expected,choices=[])
    for letter,a in opts.items():
        e=Episode(key).prefix(t)
        before=e.grid.copy()
        assert digest(before)==expected
        assert snapshot(e)[0]["options"]==opts
        trigger=action_condition(before,a)
        e.play(a)
        changes=[]
        if e.status=="running":
            colors=set(before.reshape(-1).tolist())|set(e.grid.reshape(-1).tolist())
            changes=[[c,d] for c in sorted(colors) for d in EFFECTS if holds(before,e.grid,c,d)]
        result["choices"].append(dict(letter=letter,action=a,condition=trigger,status=e.status,after=digest(e.grid),effects=changes))
    assert result["choices"] and len(set(z["action"] for z in result["choices"]))==len(opts)
    return result


def plan():
    bank=read_json(DS/"manifest.json")
    samples=read_json(DS/"actions_test.json")
    actions={(s["key"],s["t"]):s for s in samples}
    assert len(actions)==len(samples)
    jobs=[]
    for k in WINDOWS:
        for key in keys("test"):
            t=len(LEVELS[key]["path"])-k
            if t<=0:continue
            opts=actions[key,t]["options"]
            jobs.append((key,k,t,opts,bank[key]["frames"][t]))
    assert len(jobs)==755
    return jobs


def audit(rows,jobs):
    counts=Counter()
    actual={(r["key"],r["t"]):r for r in read_json(DS/"labels_test.json")}
    for r,(key,k,t,opts,h) in zip(rows,jobs,strict=True):
        assert (key,k,t,h)==(r["key"],r["window"],r["prefix"],r["start"])
        choices=r["choices"]
        assert {z["letter"]:z["action"] for z in choices}==opts
        labels=actual[key,t]
        for z in choices:
            if z["letter"] in labels["same"]:
                assert z["after"]==labels["after"] and z["status"]=="running"
                counts["known_matches"]+=1
            if z["action"]==LEVELS[key]["path"][t]:
                assert z["after"]==labels["after"] and z["status"]=="running"
                counts["exact_replays"]+=1
            counts["total"]+=1
            counts[z["status"]]+=1
    return dict(counts)


def verified():
    data=read_json(FILE)
    assert data["script"]==sha(Path(__file__))
    assert data["audit"]==audit(data["rows"],plan())
    return {(row["key"],row["window"]):row for row in data["rows"]}


def main(workers):
    check_inputs()
    jobs=plan()
    work=sorted(jobs,key=lambda x:-(x[2]+1)*len(x[3]))
    index={}
    with get_context("fork").Pool(workers,maxtasksperchild=20) as pool:
        for row in pool.imap_unordered(compute,work,chunksize=3):
            index[row["key"],row["window"]]=row
            if len(index)%75==0:print("Checked",len(index),"of",len(work),"states",flush=True)
    rows=[index[key,k] for key,k,*_ in jobs]
    data=dict(script=sha(Path(__file__)),audit=audit(rows,jobs),rows=rows)
    save(FILE,data)
    assert len(verified())==755
    print("Checked intervention outcomes",data["audit"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    main(p.parse_args().workers)
