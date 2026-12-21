"""Replay every complete trial from reset in a fresh native instance, including shared tails."""
from collections import Counter
from multiprocessing import get_context
import argparse
import time
from reach4_core import *
from reach4_verify import OUT
from reach4_analysis import trusted
from world import Episode

BASES=None


def packed(x):
    return json.dumps(x,separators=(",",":"),ensure_ascii=True).encode("ascii")


def replay(job):
    name,k,expected,tail=job
    s=Episode(name)
    record=BASES[name]
    m=len(record["actions"])
    assert 1<=k<=m and 1<=len(tail)<=k
    assert digest(s.grid)==record["frames"][0] and s.status=="running"
    for i in range(m-k):
        s.play(record["actions"][i])
        assert s.status=="running" and digest(s.grid)==record["frames"][i+1]
    assert len(s.history)==m-k
    for action,sentence,observed in tail:
        s.play(action)
        assert digest(s.grid)==observed
    if s.status=="running":
        assert len(s.history)==m
        got="cutoff"
    else:
        got=s.status
    assert got==expected and len(s.frames)==len(s.history)+1
    return name,k,got,len(s.history),len(tail)


def audit(stage,workers):
    global BASES
    start=time.monotonic()
    rows=trusted(stage)
    folder=HERE/"artifacts/reach4-study/repeat-ascending" if stage=="repeat" else ROOT/stage/"test"
    BASES=load(folder/"prefixes.json.gz")["bases"]
    assert list(BASES)==keys("test")
    track={name:[] for name in BASES}
    signature=hashlib.sha256(packed(BASES))
    tasks=[]
    for k,group in enumerate(schedule(BASES),1):
        record=load(folder/"parts"/f"{k:03}.json.gz")
        lookup={d["key"]:d for d in record["trials"]}
        for (name,t),event in zip(group,record["predictions"],strict=True):
            r=BASES[name]
            if event[0]==r["actions"][t]:
                action=[event[0],"" if stage=="repeat" else event[1],r["frames"][t+1]]
                tail=[action]+track[name]
            else:
                node=lookup[name]
                tail=[[a[0],"" if stage=="repeat" else a[1],h]
                      for a,h in zip(node["events"],node["frames"],strict=True)]
            expect=record["results"][name]
            assert rows[name]["attempts"][k-1]==[k,*expect] and len(tail)==expect[1]
            track[name]=tail
            job=[name,k,expect[0],tail]
            tasks.append(job)
            signature.update(packed(job))
    assert len(tasks)==5863
    print("Prepared unshared trials",stage,len(tasks),round(time.monotonic()-start,1),flush=True)
    states=Counter()
    winners={name:[] for name in BASES}
    logical=executed=0
    with get_context("fork").Pool(workers,maxtasksperchild=24) as pool:
        for i,(name,k,status,count,steps) in enumerate(pool.imap(replay,tasks,chunksize=3),1):
            assert [name,k,status]==tasks[i-1][:3]
            executed+=count
            logical+=steps
            states[status]+=1
            if status=="advance":winners[name].append(k)
            if i%500==0:print("Native replay",stage,i,"trials",executed,"actions",round(time.monotonic()-start,1),flush=True)
    assert logical==read_json(OUT/"checked"/(stage+"-test.json"))["logical"]
    assert all(wins==rows[name]["won"] for name,wins in winners.items())
    assert executed-logical==sum(sum(range(r["m"])) for r in rows.values())
    result=dict(stage=stage,trials=len(tasks),statuses=dict(states),logical=logical,prefix_steps=executed-logical,
                actions=executed,observation_checks=executed+len(tasks),signature=signature.hexdigest(),
                verifier=sha(Path(__file__)),summary=sha(folder/"summary.json"))
    save(OUT/"checked"/(stage+"-native.json"),result)
    print("Complete direct replay",stage,dict(states),executed,logical,
          signature.hexdigest(),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("repeat",*STAGES))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    audit(args.stage,args.workers)
