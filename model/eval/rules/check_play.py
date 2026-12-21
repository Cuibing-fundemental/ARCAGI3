"""Check paired starts, replay trajectories and summarize real game completion."""
from collections import Counter, defaultdict
from itertools import product
import random,sys
import multiprocessing as mp
import numpy as np
from play import b, init_level, keys, SEEDS, DEST, ARMS, TEST

def replay(job):
    folder,d=job
    key=d["key"]
    seed=d["seed"]
    random.seed(seed)
    np.random.seed(seed)
    e,f=init_level(key)
    level=e.level_index
    for a in b.PATHS[key]["actions"][:d.get("prefix",0)]:
        f,status=b.run_step(e,a,"official",level)
        assert status=="running"
    assert b.digest(f)==d["start"]
    frames=[f]
    state="running"
    for a,h,*_ in d["steps"]:
        assert state=="running"
        assert (6 if a>=4096 else a) in e._available_actions
        f,state=b.run_step(e,a,"official",level)
        assert b.digest(f)==h,(key,seed,d["arm"],h)
        frames.append(f)
    assert state=={"budget":"running","exhausted":"running"}.get(d["status"],d["status"])
    if state=="advance":
        trace=DEST/"verified"
        trace.mkdir(exist_ok=True)
        path=trace/f'{folder}.{key}.{seed}.{d["arm"]}.npz'
        np.savez_compressed(path,frames=np.stack(frames),actions=[x[0] for x in d["steps"]])
    return state

def calibration(key):
    e,_=init_level(key)
    level=e.level_index
    state="running"
    for a in b.PATHS[key]["actions"]:
        assert state=="running"
        _,state=b.run_step(e,a,"official",level)
    assert state=="advance"
    return key

def summarize(folder):
    rows=[b.read_json(f) for f in sorted((DEST/folder).glob("*.json"))]
    seeds=SEEDS[:3] if folder.startswith("beam") else SEEDS
    pairs=defaultdict(dict)
    for d in rows:
        k,s,a=d["key"],d["seed"],d["arm"]
        group=pairs[k,s]
        assert a not in group
        group[a]=d
        assert len(d["steps"])<=d["budget"]
        assert d.get("expansions",0)<=d["budget"]
    assert set(pairs)==set(product(keys(),seeds)),(len(pairs),folder)
    for group in pairs.values():
        assert set(group)==set(ARMS)
        assert all(len({d.get(field) for d in group.values()})==1 for field in ("budget","start","prefix"))
    with mp.get_context("fork").Pool(8,maxtasksperchild=10) as pool:
        results=Counter(pool.imap_unordered(replay,((folder,d) for d in rows)))
    print(folder,results,flush=True)
    summary={"protocol":folder,"seeds":seeds,"verified":len(rows),"arms":{},"comparisons":{}}
    for a in ARMS:
        rs=[x for x in rows if x["arm"]==a]
        wins=[x for x in rs if x["status"]=="advance"]
        game_rates={g:sum(r["key"].startswith(g) for r in wins)/sum(r["key"].startswith(g) for r in rs) for g in TEST}
        summary["arms"][a]=dict(n=len(rs),wins=len(wins),win_rate=len(wins)/len(rs),
          macro=float(np.mean(list(game_rates.values()))),by_game=game_rates,
          total_steps=sum(len(r["steps"]) for r in rs),overrides=sum(t[3] for r in rs for t in r["steps"] if len(t)>3),
          outcomes=Counter(r["status"] for r in rs),expanded=sum(r.get("expansions",0) for r in rs),
          solved=Counter(r["key"] for r in wins),
          solutions=[(r["key"],r["seed"],len(r["steps"]),r.get("expansions")) for r in wins])
        print(a,len(wins),len(rs),summary["arms"][a]["solved"],flush=True)
    for ctrl in ("base","none"):
        diff=np.array([summary["arms"]["general"]["by_game"][g]-summary["arms"][ctrl]["by_game"][g] for g in TEST])
        signs=np.array(list(product([-1,1],repeat=len(TEST))))
        tally=Counter()
        for group in pairs.values():
            one,two=(group[x]["status"]=="advance" for x in ("general",ctrl))
            tally["both" if one and two else "general_only" if one else "control_only" if two else "neither"]+=1
            if [x[0] for x in group["general"]["steps"]]!=[x[0] for x in group[ctrl]["steps"]]: tally["different_paths"]+=1
        summary["comparisons"][ctrl]=dict(paired=tally,macro_delta=float(diff.mean()),
            positive=int((diff>0).sum()),negative=int((diff<0).sum()),
            permutation_p=float(np.mean(abs(signs@diff)>=abs(diff.sum())-1e-10)))
    b.save(DEST/(folder+"-summary.json"),summary)
    print(summary["comparisons"],flush=True)

if __name__=="__main__":
    for f in sys.argv[1:]:
        if f=="control":
            with mp.get_context("fork").Pool(6,maxtasksperchild=5) as pool:
                ok=pool.map(calibration,keys())
                print("Positive controls passed",len(ok),flush=True)
                b.save(DEST/"controls.json",ok)
        else:
            summarize(f)
