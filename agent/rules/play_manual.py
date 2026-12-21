"""Compare manuals holding the SFT goal predictions fixed in the same search."""
import random, multiprocessing as mp
import numpy as np
from play import DEST, b, SEEDS, keys
from play_search import search,init_level
MODES=("no_manual","base_manual")
def run(job):
    key,seed,arm=job
    folder=DEST/"manual"
    dest=folder/f"{key}.{seed}.{arm}.json"
    if dest.exists(): return b.read_json(dest)["status"]
    data=b.read_json(DEST/"inputs.json")[key[:4]]
    policy=dict(manual=data["none" if arm=="no_manual" else "base"]["manual"],goals=data["general"]["goals"])
    random.seed(seed)
    np.random.seed(seed)
    path,n,found,win=search(key,policy,data["actions"],seed,768,4)
    eng,grid=init_level(key)
    start=b.digest(grid)
    level=eng.level_index
    status="running"
    steps=[]
    for a in path:
        assert status=="running"
        grid,status=b.run_step(eng,a,"official",level)
        steps.append([a,b.digest(grid)])
    assert (status=="advance")==win
    outcome="advance" if win else "budget" if n==768 else "exhausted"
    b.save(dest,dict(key=key,arm=arm,seed=seed,budget=768,width=4,start=start,status=outcome,steps=steps,expansions=n,observations=found))
    return outcome

if __name__=="__main__":
    from collections import Counter
    from check_play import replay
    (DEST/"manual").mkdir(exist_ok=True)
    jobs=[(k,s,a) for k in keys()[4:]+keys()[:4] for s in SEEDS[:3] for a in MODES]
    stats=Counter()
    with mp.get_context("fork").Pool(8,maxtasksperchild=4) as pool:
        for i,r in enumerate(pool.imap_unordered(run,jobs),1):
            stats[r]+=1
            if i%30==0 or i==len(jobs): print(i,len(jobs),stats,flush=True)
    rows=[b.read_json(p) for p in (DEST/"manual").glob("*.json")]
    assert len(rows)==len(jobs)
    with mp.get_context("fork").Pool(6,maxtasksperchild=8) as pool:
        print("Verified",Counter(pool.imap_unordered(replay,(("manual",d) for d in rows))))
    summary={}
    for a in MODES:
        wins=[r for r in rows if r["arm"]==a and r["status"]=="advance"]
        summary[a]=dict(n=len(rows)//2,wins=len(wins),solved=Counter(r["key"] for r in wins),
                        solutions=sorted((r["key"],r["seed"],len(r["steps"]),r["expansions"]) for r in wins))
    b.save(DEST/"manual-summary.json",summary)
    print({k:v["solved"] for k,v in summary.items()})