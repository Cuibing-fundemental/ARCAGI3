"""Independent native replay of adaptive tests, including all intermediate actions and observations."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from math import isclose
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from reach4_jump import OUT,ARMS,HERE,LEVELS,DS,keys,save,read_json,sha,load,digest,specification
from reach4_metric import score
from reach4_history import History
from reach4_verify import images,advance,check_action
import reach4_verify
from world import Episode

CHECKED=HERE/"stride-study/checked"


def walk(key,m,attempts):
    visits=iter(attempts)
    ok=[]
    seen=[]
    def take(k,phase):
        d=next(visits)
        assert (d["key"],d["k"],d["phase"],d["round"])==(key,k,phase,len(seen)+1)
        assert d["prefix"]==m-k and 1<=len(d["events"])<=k and k not in [v[0] for v in seen]
        passed=d["status"]=="advance"
        seen.append([k,phase,int(passed)])
        if passed:ok.append(k)
        return passed
    best=0
    if take(1,"initial"):
        best=1
        for top in range(6,m+5,5):
            if best==m:break
            end=min(top,m)
            if take(end,"jump"):
                best=end
                continue
            for probe in range(best+1,end):
                if not take(probe,"linear"):break
                best=probe
            break
    assert next(visits,None) is None
    assert best==max(ok,default=0)
    return dict(key=key,m=m,k=best,points=score(m,best),trace=seen,tested_wins=ok,
                source=LEVELS[key]["source"],family=LEVELS[key]["game"])


def check_job(arg):
    key,goal,attempts,control=arg
    reach4_verify.CONTROL=control
    moves=LEVELS[key]["path"]
    m=len(moves)
    assert goal["m"]==m and goal["actions"]==moves[:-1] and len(goal["frames"])==m
    result=walk(key,m,attempts)
    counts=Counter()
    for query in attempts:
        episode=Episode(key)
        h=History()
        penalties=Counter()
        assert digest(episode.grid)==goal["frames"][0]
        for j,a in enumerate(moves[:query["prefix"]]):
            assert advance(episode,h,penalties,a)==goal["frames"][j+1]
            assert episode.status=="running"
            counts["prefix"]+=1
        assert query["initial"]==digest(episode.grid)==goal["frames"][m-query["k"]]
        actual=[]
        for step in query["events"]:
            assert episode.status=="running"
            a=check_action(episode,h,step[:-1],penalties)
            assert advance(episode,h,penalties,a)==step[-1]
            counts["steps"]+=1
            counts["rule_choice"]+=int(len(step[4])>1)
            actual.append(a)
        status=episode.status
        if status=="running":
            assert query["k"]==len(actual)
            status="cutoff"
        assert status==query["status"]
        counts["trials"]+=1
        if status=="advance":counts["wins"]+=1
    return result,counts


def verify_raw(raw,data,split,workers,control=False):
    ids=keys(split)
    assert list(raw["bases"])==ids
    assert images(raw["images"])==len(raw["images"])
    hashes=set()
    manifest=read_json(DS/"manifest.json")
    for key,ref in raw["bases"].items():
        assert ref["frames"]==manifest[key]["frames"][:ref["m"]]
        hashes.update(ref["frames"])
    trialset=defaultdict(list)
    active=defaultdict(list)
    for trial in raw["trials"]:
        trialset[trial["key"]].append(trial)
        active[trial["round"]].append(trial)
        hashes.update(e[-1] for e in trial["events"])
    assert set(hashes)==set(raw["images"])
    assert list(trialset)==ids
    assert [r["round"] for r in raw["trials"]]==sorted(r["round"] for r in raw["trials"])
    assert len(data["rounds"])==len(active)
    for j,stat in enumerate(data["rounds"],1):
        rows=active[j]
        assert stat["round"]==j and stat["queries"]==len(rows)
        assert stat["steps"]==sum(len(t["events"]) for t in rows)
        assert stat["wins"]==sum(t["status"]=="advance" for t in rows)
        assert stat["probes"]==[t["k"] for t in rows]
        assert [t["key"] for t in rows]==[key for key in ids if len(trialset[key])>=j]
    tasks=[(key,raw["bases"][key],trialset[key],control) for key in ids]
    rows=[]
    counts=Counter()
    with get_context("fork").Pool(workers,maxtasksperchild=20) as pool:
        for record,c in pool.imap(check_job,tasks,chunksize=2):
            rows.append(record)
            counts.update(c)
    assert rows==data["records"] and data["levels"]==len(ids)
    for src,dest in (("trials","starts"),("steps","steps"),("wins","wins")):assert counts[src]==data[dest]
    assert isclose(data["mean"],mean(r["points"] for r in rows))
    assert isclose(data["avg_k"],mean(r["k"] for r in rows))
    assert data["full"]==sum(r["k"]==r["m"] for r in rows)
    assert data["positive"]==sum(r["k"]>0 for r in rows)
    return dict(counts)|dict(images=len(hashes))


def audit(tag,workers,split="test"):
    folder=OUT/tag/split
    files=("protocol.json","summary.json","rollouts.json.gz")
    hashes={n:sha(folder/n) for n in files}
    cfg=read_json(folder/"protocol.json")
    intended=specification(tag,split)
    intended["actors"]=list(intended["actors"])
    if tag!="repeat":assert cfg.pop("runtime")["device"]
    assert cfg==intended
    data=read_json(folder/"summary.json")
    assert data["rollouts"]==hashes["rollouts.json.gz"] and data["protocol"]==hashes["protocol.json"]
    counts=verify_raw(load(folder/"rollouts.json.gz"),data,split,workers,tag=="repeat")
    save(CHECKED/f"{tag}-{split}.json",dict(stage=tag,counts=counts,files=hashes,verifier=sha(Path(__file__)),
        api=sha(HERE/"reach4_verify.py"),method="independent native engine reset for each actual query"))
    print("Verified jump search",tag,split,round(data["mean"],6),data["full"],counts,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stages",nargs="+",choices=ARMS)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--split",choices=("dev","test"),default="test")
    args=p.parse_args()
    for tag in args.stages:audit(tag,args.workers,args.split)
