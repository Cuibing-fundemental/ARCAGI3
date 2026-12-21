"""Check whether a sampled first action still permits a native win under the demonstrated suffix."""
from collections import Counter,defaultdict
from multiprocessing import get_context
from functools import lru_cache
from pathlib import Path
import argparse
import gc
from reach4_core import HERE,LEVELS,load,save,sha,digest
from reach4_learning import TRAIN,REPLICAS,MAX_K,curriculum
from reach4_history import _isolated_game

OUT=HERE/"reach4-study"


@lru_cache(maxsize=8192)
def finish_reference(name,k,first):
    level=LEVELS[name]
    assert level["split"]=="train" and 1<=k<=min(MAX_K,len(level["path"]))
    episode=_isolated_game(name)
    path=level["path"]
    episode.prefix(len(path)-k)
    initial=digest(episode.grid)
    episode.play(first)
    observed=digest(episode.grid)
    used=1
    for a in path[len(path)-k+1:]:
        if episode.status!="running":break
        if (a if a<4096 else 6) not in episode.legal():break
        episode.play(a)
        used+=1
    if first==path[-k]:assert used==k and episode.status=="advance"
    return int(episode.status=="advance"),used,initial,observed


def value(trace):
    first=trace["events"][0]
    v,steps,begin,after=finish_reference(trace["key"],trace["k"],first[0])
    assert begin==trace["initial"] and after==first[-1]
    if trace["k"]==1:assert v==int(trace["status"]=="advance")
    return v


def check(data):
    key,k,group=data
    assert len(group)==REPLICAS and all(r["key"]==key and r["k"]==k for r in group)
    original=LEVELS[key]["path"][-k]
    first=[r["events"][0][0] for r in group]
    task=[int(r["status"]=="advance") for r in group]
    continued=[value(r) for r in group]
    return dict(key=key,source=LEVELS[key]["source"],k=k,reference=original,actions=first,
                wins=task,continued=continued)


def profile(rows):
    counts=Counter()
    calls=set()
    for r in rows:
        n=r["k"]
        task=r["wins"]
        possible=r["continued"]
        varied=len(set(possible))==2
        mixed=len(set(task))==2
        counts.update(groups=1,terminal_mixed=int(mixed),first_mixed=int(varied),
                      either_mixed=int(mixed or varied),new_when_failed=int(varied and not any(task)),
                      one_good=int(any(possible)),actual_wins=sum(task),continued_wins=sum(possible))
        for a,t,c in zip(r["actions"],task,possible,strict=True):
            calls.add((r["key"],n,a))
            counts.update(alternate=int(c and a!=r["reference"]),different_solution=int(t and not c))
    counts["unique_actions"]=len(calls)
    return dict(counts)


def run(workers):
    groups=[]
    book=TRAIN/"rl"/"rollouts"
    order=curriculum()
    for i,(k,names) in enumerate(order,1):
        batch=load(book/f"{i:03}.json.gz")
        for j,key in enumerate(names):
            traces=batch["traces"][j*REPLICAS:(j+1)*REPLICAS]
            groups.append((key,k,traces))
    assert len(groups)==1744
    with get_context("fork").Pool(workers,maxtasksperchild=40) as pool:
        rows=list(pool.imap(check,groups,chunksize=5))
    by_k=[profile([r for r in rows if r["k"]==k]) for k in range(1,MAX_K+1)]
    all_counts=profile(rows)
    assert all_counts["terminal_mixed"]==475 and all_counts["actual_wins"]==1592
    assert by_k[0]["first_mixed"]==by_k[0]["terminal_mixed"]
    remaining=[r for r in rows if r["k"]>2]
    late=profile(remaining)
    long=profile([r for r in rows if r["k"]>=5])
    data=dict(all=all_counts,from_three=late,from_five=long,windows=by_k,groups=rows,script=sha(__file__))
    save(OUT/"checked/first-credit.json",data)
    print("All transitions",all_counts)
    print("Windows 3 to 10",late)
    print("Windows 5 to 10",long)
    for k,c in enumerate(by_k,1):
        print("Range",k,c["groups"],c["terminal_mixed"],c["first_mixed"],c["new_when_failed"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    run(p.parse_args().workers)
