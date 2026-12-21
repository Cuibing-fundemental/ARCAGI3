"""Evaluate frozen rule summaries in real ARC episodes. No test actions in policy."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse, json, math, random, hashlib, multiprocessing as mp
import numpy as np
from make_data import TEST, HERE, OUT, load, cue
from score_books import parse
from replay import b

DEST=HERE/"results"/"play"
VEC={"shifts up":(0,-1),"shifts down":(0,1),"shifts left":(-1,0),"shifts right":(1,0)}
SEEDS=(4711,4712,4713,4714,4715)
ARMS=("none","base","general")
def records(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def compile_inputs():
    # Recover the aliases of demonstrated controls without using evaluation labels.
    observations=records(OUT/"books-test.jsonl")
    panels=records(OUT/"blind.jsonl")
    bundle={}
    for g in TEST:
        frames,meta=load(HERE/"cache"/f"official-{g}.npz")
        counts=Counter()
        for i,(_,split,_,a,_,_) in enumerate(meta):
            if split=="support":
                counts[dict(cue(a,frames[i]))["action"]]+=1
        entry={"actions":dict(counts)}
        for mode in ARMS:
            manuals=defaultdict(Counter)
            goals=Counter()
            if mode!="none":
                folder=HERE/"results"/mode
                responses={r["id"]:r["generated"] for r in b.read_json(folder/"books-test-generated.json")}
                choices={r["id"]:r for r in b.read_json(folder/"test-normal.json")}
                for row in observations:
                    if row["game"]!=g: continue
                    lookup={}
                    for i,(alias,_) in zip(row["support"],row["facts"],strict=True):
                        assert meta[i][1]=="support"
                        a=meta[i][3]
                        control=f"key {a}" if alias.startswith("key ") else alias
                        assert control in dict(cue(a,frames[i])).values()
                        assert lookup.setdefault(alias,control)==control
                    used=set()
                    for alias,claim,_ in parse(responses[row["id"]]):
                        if alias in lookup and alias not in used and claim and 0<=claim[0]<16:
                            manuals[lookup[alias]][claim]+=1
                            used.add(alias)
                for row in panels:
                    if row["kind"]=="goal" and row["id"].startswith("official-"+g+"-"):
                        p=choices[row["id"]]
                        goals[row["names"][p["col"]]]+=p["sign"]
            entry[mode]={"manual":{k:[*v.most_common(1)[0][0]] for k,v in manuals.items()},
                         "goals":dict(goals)}
        bundle[g]=entry
    DEST.mkdir(exist_ok=True)
    b.save(DEST/"inputs.json",bundle)

def init_level(key):
    game=key.split("-")[0]
    folder,=(b.ENVS/"official"/game).iterdir()
    module=b.load_module(folder/(game+".py"))
    cls,=[c for c in vars(module).values() if isinstance(c,type) and c.__module__==module.__name__ and issubclass(c,b.ARCBaseGame)]
    eng=cls()
    res=eng.perform_action(b.ActionInput(id=b.GameAction.RESET),raw=True)
    level=int(key[-2:])-1
    if level:
        eng._score=level
        eng.set_level(level)
        grid=eng.camera.render(eng.current_level.get_sprites())
    else:
        grid=res.frame[-1]
    grid=np.asarray(grid,np.uint8)
    assert b.digest(grid)==b.ANCHORS[key]["initial_frame"]
    return eng,grid

def keys():
    result=[]
    for g in TEST:
        ids=sorted(k for k in b.ANCHORS if k.startswith(g+"-official-"))
        result+=ids[(len(ids)+1)//2:]
    assert len(result)==43
    return result

def gridinfo(grid):
    core=grid[4:60,4:60]
    sizes=np.bincount(core.ravel(),minlength=16)
    ys,xs=np.indices(core.shape)
    x=np.bincount(core.ravel(),weights=xs.ravel(),minlength=16)/sizes.clip(1)+4
    y=np.bincount(core.ravel(),weights=ys.ravel(),minlength=16)/sizes.clip(1)+4
    return sizes,x,y

def utility(claim,features,goals):
    # Estimate the signed improvement in relevant goal features from one rule.
    c,e=claim
    n,x,y=features
    if not n[c] and e!="grows": return 0.
    dx,dy=VEC.get(e,(0,0))
    da=int(e=="grows")-int(e=="shrinks")
    total=weight=0
    for name,w in goals.items():
        tokens=name.split()
        first=int(tokens[1])
        if tokens[2]=="to":
            second=int(tokens[4])
            if c not in (first,second) or not n[first] or not n[second] or not (dx or dy): continue
            other=first if second==c else second
            change=dx*np.sign(x[c]-x[other])+dy*np.sign(y[c]-y[other])
        elif first!=c: continue
        elif tokens[2]=="area" and da: change=da
        elif tokens[2]=="mean" and (dx or dy): change=dx if tokens[3]=="x" else dy
        else: continue
        weight+=abs(w)
        total+=change*w
    return float(total/max(weight,1))

def actions(grid,legal,counts,rng):
    # Same weak early action-frequency prior in all arms, including no rules.
    options=[]
    for a in legal:
        if a==6: continue
        options.append((a,counts.get(f"key {a}",0)+1))
    if 6 in legal:
        bycolor=[(int(name.split()[-1]),w) for name,w in counts.items() if name.startswith("click color")]
        if not bycolor: bycolor=[(int(c),1) for c in np.unique(grid)]
        for color,w in bycolor:
            ids=np.flatnonzero(grid==color)
            if len(ids):
                options.append((4096+int(ids[rng.randrange(len(ids))]),w+1))
        options.append((4096+rng.randrange(4096),1))
    return options

def advice(grid,a,info,manual,goals):
    for _,key in cue(a,grid):
        if key in manual:
            return utility(manual[key],info,goals)
    return 0.

def run_episode(eng,grid,policy,counts,rng,budget):
    level=eng.level_index
    visited=Counter()
    failures=Counter()
    steps=[]
    initial=b.digest(grid)
    for step in range(budget):
        sig=grid[4:60,4:60].tobytes()
        info=gridinfo(grid)
        candidates=actions(grid,eng._available_actions,counts,rng)
        scores=[]
        for a,w in candidates:
            effect=advice(grid,a,info,policy["manual"],policy["goals"])
            prior=math.log(w)*0.65
            penalty=2*visited[sig,a]+min(3,failures[a])
            noise=-math.log(-math.log(max(1e-10,rng.random())))
            scores.append((prior+noise+1.55*effect-penalty,a,effect,prior+noise-penalty))
        _,a,effect,_=max(scores)
        changed=a!=max(scores,key=lambda s:s[-1])[1]
        visited[sig,a]+=1
        grid,status=b.run_step(eng,a,"official",level)
        moved=grid[4:60,4:60].tobytes()!=sig
        failures[a]=0 if moved else failures[a]+1
        steps.append([a,b.digest(grid),int(moved),int(changed)])
        if status!="running": break
    return dict(start=initial,status=status if status!="running" else "budget",steps=steps)
def evaluate(spec):
    key,seed,arm,tail=spec
    g=key.split("-")[0]
    data=b.read_json(DEST/"inputs.json")[g]
    folder=DEST/("full" if not tail else f"tail{tail}")
    dest=folder/f"{key}.{seed}.{arm}.json"
    if dest.exists(): return b.read_json(dest)["status"]
    random.seed(seed)
    np.random.seed(seed)
    eng,grid=init_level(key)
    prefix=0
    if tail:
        path=b.PATHS[key]["actions"]
        prefix=max(0,len(path)-tail)
        for a in path[:prefix]:
            grid,status=b.run_step(eng,a,"official",eng.level_index)
            assert status=="running"
    budget=128 if not tail else tail
    policy=data[arm]
    result=run_episode(eng,grid,policy,data["actions"],random.Random(seed),budget)
    b.save(dest,dict(key=key,seed=seed,arm=arm,prefix=prefix,budget=budget,**result))
    return result["status"]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=10)
    p.add_argument("--tail",type=int,default=0)
    p.add_argument("--prepare",action="store_true")
    opts=p.parse_args()
    if opts.prepare: compile_inputs()
    folder=DEST/("full" if not opts.tail else f"tail{opts.tail}")
    folder.mkdir(exist_ok=True)
    jobs=[(key,seed,arm,opts.tail) for seed in SEEDS for key in keys() for arm in ARMS]
    counts=Counter()
    with mp.get_context("fork").Pool(opts.workers,maxtasksperchild=6) as pool:
        for i,state in enumerate(pool.imap_unordered(evaluate,jobs),1):
            counts[state]+=1
            if i%50==0 or i==len(jobs): print(i,len(jobs),counts,flush=True)
if __name__=="__main__": main()
