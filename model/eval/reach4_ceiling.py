"""Local post-hoc oracle. Check shortest completion under the *entire* observable action menu."""
import argparse
import json
from collections import Counter
from statistics import mean
from multiprocessing import get_context
from reach4_paths import Optimal,OUTPUT,EVIDENCE,OUT
from reach4_history import Player
from reach4_core import keys,LEVELS,digest,save,read_json,sha
from reach4_metric import score


def inspect(name):
    graph=Optimal(name)
    route=LEVELS[name]["path"]
    m=len(route)
    rejected=set()
    expanded=0
    menu_checks=0

    def start(sequence):
        p=Player(name)
        for a in sequence:p.play(a)
        assert p.e.status=="running"
        return p

    def search(state,sequence):
        nonlocal expanded
        depth=len(sequence)
        if depth==m:
            assert graph.game.is_goal(state)
            return []
        p=start(sequence)
        options=list(p.ask().options.values())
        # At fixed depth the action menu uses the current picture, legal commands
        # and the level's immutable training-library mask. No policy scores enter.
        cache_key=(depth,graph.identity(state),digest(p.e.grid),tuple(options))
        if cache_key in rejected:return None
        expanded+=1
        options.sort(key=lambda a:a!=route[depth])
        for a in options:
            after=graph.game.transition(state,a)
            if graph.suffix(after,depth+1) is None:continue
            suffix=search(after,sequence+[a])
            if suffix is not None:return [a]+suffix
        rejected.add(cache_key)
        return None

    rows=[]
    previous=[]
    for k in range(1,m+1):
        t=m-k
        before=route[:t]
        actor=start(before)
        options=list(actor.ask().options.values())
        if previous is not None and route[t] in options:
            chosen=[route[t]]+previous
        else:
            chosen=search(graph.initial(t),before)
        previous=chosen
        frames=[digest(actor.e.grid)]
        if chosen is not None:
            assert len(chosen)==k
            for i,move in enumerate(chosen):
                assert move in actor.ask().options.values()
                menu_checks+=1
                actor.play(move)
                frames.append(digest(actor.e.grid))
                assert actor.e.status==("advance" if i+1==k else "running")
        rows.append(dict(k=k,first=options,solution=chosen,observed=frames))
    best=max((r["k"] for r in rows if r["solution"] is not None),default=0)
    return dict(key=name,records=rows,m=m,k=best,points=score(m,best),
                tried=expanded,failure_states=len(rejected),verified_menu_steps=menu_checks)


def run(workers):
    menu=read_json(OUTPUT)
    active={(r["key"],r["k"]):r for r in menu["rows"]}
    proof=read_json(EVIDENCE)
    names=sorted([x for x in keys("test") if LEVELS[x]["source"]=="custom"],key=lambda x:-proof[x]["expanded"])
    assert len(names)==90
    rows=[]
    totals=Counter()
    with get_context("fork").Pool(workers,maxtasksperchild=3) as pool:
        for row in pool.imap_unordered(inspect,names):
            name=row["key"]
            for outcome in row["records"]:
                r=active[name,outcome["k"]]
                assert outcome["observed"][0]==r["start"]
                assert [c["move"] for c in r["choices"]]==outcome["first"]
                if outcome["solution"] is not None:
                    a=outcome["solution"][0]
                    assert any(c["move"]==a and c["path"] is not None for c in r["choices"])
                totals["starts"]+=1
                totals["solvable"]+=int(outcome["solution"] is not None)
            totals["positive"]+=int(row["k"]>0)
            totals["independent"]+=int(row["k"]==row["m"])
            totals["verified_menu_steps"]+=row["verified_menu_steps"]
            rows.append(row)
            if len(rows)%10==0:print("Custom menu search",len(rows),flush=True)
    assert totals["starts"]==787
    totals["mean"]=mean(r["points"] for r in rows)
    save(OUT/"checked/custom-ceiling.json",dict(counts=dict(totals),levels=sorted(rows,key=lambda r:r["key"]),
                verifier=sha(__file__),source=sha(OUTPUT)))
    print("Verified complete menu oracle",dict(totals),flush=True)
    print("Limited levels",[(r["key"],r["k"],r["m"])for r in rows if r["k"]<r["m"]],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    run(args.workers)
