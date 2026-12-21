"""Auxiliary bounded simulator search. Every success requires a fresh engine replay."""
from play import (ARMS,SEEDS,DEST,b,gridinfo,init_level,actions,advice,keys)
from collections import Counter
import numpy as np
import copy, random, math, argparse, multiprocessing as mp

def measure(grid,goals):
    n,x,y=gridinfo(grid)
    core=grid[4:60,4:60]
    values={}
    for name in goals:
        t=name.split()
        c=int(t[1])
        if t[2]=="area": values[name]=int(n[c])
        elif t[2]=="occupied": values[name]=int((core==c).any(axis=0 if t[3]=="x" else 1).sum())
        elif n[c]:
            if t[2]=="mean": values[name]=round(x[c] if t[3]=="x" else y[c])
            else:
                d=int(t[4])
                if n[d]: values[name]=abs(round(x[c])-round(x[d]))+abs(round(y[c])-round(y[d]))
    return values,(n,x,y)

def heuristic(values,initial,goals):
    score=0
    for key,v in values.items():
        if key not in initial: continue
        base=initial[key]
        scale=max(3,base*.15) if key.endswith("area") else 8
        score+=goals[key]*math.tanh((v-base)/scale)
    return score/20

def options(grid,legal,counts,rng):
    pool=actions(grid,legal,counts,rng)
    keys=[a for a,w in pool if a<4096]
    clicks=[(rng.random()**(1/w),a) for a,w in pool if a>=4096]
    if clicks:
        keys.extend(a for _,a in sorted(clicks,reverse=True)[:max(2,6-len(keys))])
        if len(keys)<4:
            for _ in range(4-len(keys)):
                p=actions(grid,legal,counts,rng)
                keys.append(max((rng.random()**(1/w),a) for a,w in p if a>=4096)[1])
    return list(dict.fromkeys(keys))

def search(key,policy,counts,seed,limit,width):
    eng,grid=init_level(key)
    isolated=key[:4] in {'lf52','tn36','bp35'}
    level=eng.level_index
    rng=random.Random(seed)
    goals=policy["goals"]
    initial,info=measure(grid,goals)
    frontier=[(eng,grid,[],info,0.)]
    seen={grid[4:60,4:60].tobytes()}
    expanded=0
    best=[]
    while frontier and expanded<limit:
        layer=[]
        for eng,grid,path,info,previous in frontier:
            if isolated and path:
                eng,root=init_level(key)
                for move in path:
                    root,check=b.run_step(eng,move,"official",level)
                    assert check=="running"
                assert np.array_equal(root,grid)
            choices=[]
            for a in options(grid,eng._available_actions,counts,rng):
                bonus=advice(grid,a,info,policy["manual"],goals)
                choices.append((rng.random(),a,bonus))
            for noise,a,bonus in sorted(choices,reverse=True):
                if expanded>=limit: break
                if isolated:
                    child=None
                    obs,status=b.branch_step(eng,a,"official",level)
                else:
                    child=copy.deepcopy(eng)
                    obs,status=b.run_step(child,a,"official",level)
                expanded+=1
                if status=="advance":
                    return path+[a],expanded,len(seen),True
                if status!="running": continue
                sig=obs[4:60,4:60].tobytes()
                if sig in seen: continue
                seen.add(sig)
                values,child_info=measure(obs,goals)
                score=heuristic(values,initial,goals)
                prior=0.6*previous+0.4*bonus
                rank=score+0.12*prior+0.16*noise
                layer.append((rank,child,obs,path+[a],child_info,prior))
        layer.sort(key=lambda t:t[0],reverse=True)
        frontier=[x[1:] for x in layer[:width]]
        if frontier: best=frontier[0][2]
    return best,expanded,len(seen),False

def worker(spec):
    folder,key,arm,seed,limit,width=spec
    dest=folder/f"{key}.{seed}.{arm}.json"
    if dest.exists():
        saved=b.read_json(dest)
        if not key.startswith("bp35") or saved.get("version")==3: return saved["status"]
    data=b.read_json(DEST/"inputs.json")[key[:4]]
    random.seed(seed)
    np.random.seed(seed)
    path,n,found,win=search(key,data[arm],data["actions"],seed,limit,width)
    random.seed(seed)
    np.random.seed(seed)
    eng,grid=init_level(key)
    steps=[]
    level=eng.level_index
    status="running"
    start=b.digest(grid)
    for a in path:
        assert status=="running"
        grid,status=b.run_step(eng,a,"official",level)
        steps.append([a,b.digest(grid)])
    assert (status=="advance")==win,(key,seed,arm,status,win)
    value="advance" if win else "budget" if n==limit else "exhausted"
    b.save(dest,dict(key=key,arm=arm,seed=seed,budget=limit,width=width,start=start,status=value,
                     version=3,steps=steps,expansions=n,observations=found))
    return value

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--budget",type=int,default=768)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--workers",type=int,default=11)
    opt=p.parse_args()
    folder=DEST/f"beam{opt.width}-{opt.budget}"
    folder.mkdir(exist_ok=True)
    jobs=[(folder,k,a,s,opt.budget,opt.width) for k in keys()[4:]+keys()[:4] for s in SEEDS[:opt.seeds] for a in ARMS]
    totals=Counter()
    with mp.get_context("fork").Pool(opt.workers,maxtasksperchild=4) as pool:
        for i,status in enumerate(pool.imap_unordered(worker,jobs),1):
            totals[status]+=1
            if i%15==0 or i==len(jobs): print(i,len(jobs),totals,flush=True)
if __name__=="__main__": main()
