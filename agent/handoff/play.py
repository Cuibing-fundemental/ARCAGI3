"""Closed-loop native rollouts. Evaluation has no oracle lookahead."""
import hashlib, random, json, time, os, math, gc
import numpy as np
from collections import Counter, OrderedDict
from world import LEVELS, DS, Episode, group, keys, digest, save, read_json
from perception import prompt, build, gridmask, candidate
ABC="ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class Game:
    def __init__(self,key,tail=0,seed=4711,cap=0):
        self.key=key
        self.name=group(key)
        self.tail=tail
        self.prefix=max(len(LEVELS[key]["path"])-tail,0) if tail else 0
        self.e=Episode(key).prefix(self.prefix)
        self.limit=min(self.e.budget-self.prefix,tail or cap or self.e.budget)
        self.counts=Counter()
        self.steps=[]
        self.seed=seed
        self.rng=random.Random(f"{seed}/{key}/{tail}")
        self.start=digest(self.e.grid)
        self.status="running"
        self.rows=[]

    def row(self):
        return build(self.key,self.e.frames,self.e.history,self.e.legal())

    def move(self,r,logits,temperature,avoid=True,keep=False):
        actions=list(r["options"].values())
        codes=list(r["options"])
        sig=gridmask(self.e.grid)
        penalty=np.array([2.5*self.counts[sig,z] for z in actions]) if avoid else np.zeros(len(actions))
        clean=logits[[ABC.index(c) for c in codes]].astype(float)
        assert np.isfinite(clean).all()
        score=clean-penalty
        if temperature>0:
            noise=np.array([-math.log(-math.log(max(self.rng.random(),1e-15))) for _ in actions])
            idx=int(np.argmax(score/temperature+noise))
        else:
            idx=int(score.argmax())
        z=actions[idx]
        oldbest=actions[int(clean.argmax())]
        self.counts[sig,z]+=1
        if keep:
            assert temperature>0
            old=(score-score.max())/temperature
            old=old-np.log(np.exp(old).sum())
            self.rows.append((r,codes[idx],penalty.tolist(),old.tolist()))
        self.e.play(z)
        self.steps.append([z,digest(self.e.grid),oldbest,int(sig!=gridmask(self.e.grid))])
        self.status=self.e.status
        if self.status=="running" and len(self.steps)>=self.limit: self.status="cutoff"
        return self.status

    def record(self):
        return dict(key=self.key,seed=self.seed,start=self.start,prefix=self.prefix,limit=self.limit,
                    status=self.status,tail=self.tail,steps=self.steps)

def as_logits(row,kind,rng):
    l=np.full(26,-1e8)
    for c in row["options"]: l[ABC.index(c)]=0
    if kind=="random":
        for c in row["options"]: l[ABC.index(c)]=rng.random()
    elif kind=="nearest":
        z=row["nearest"]
        if z>=4096 and not any(a>=4096 for a in row["options"].values()): return l
        if z<4096 and z not in row["options"].values(): return l
        l[ABC.index(candidate(row,z))]=1
    else: raise ValueError(kind)
    return l

def run(policy,games,manuals,temperature=0.,avoid=True,keep=False,tick=None):
    active=games.copy()
    n=0
    t=time.time()
    cache=OrderedDict()
    while active:
        rows=[g.row() for g in active]
        if isinstance(policy,str):
            logits=[as_logits(r,policy,g.rng) for r,g in zip(rows,active)]
        else:
            texts=[prompt(r,manuals[g.name]) for r,g in zip(rows,active)]
            needed={s:r["options"] for s,r in zip(texts,rows) if s not in cache}
            if needed:
                output=policy.predict([policy.encode(s,opts) for s,opts in needed.items()])
                cache.update(zip(needed,output))
            logits=[cache[s] for s in texts]
            while len(cache)>22000: cache.popitem(last=False)
        for g,r,l in zip(active,rows,logits):
            g.move(r,l,temperature,avoid,keep)
        active=[g for g in active if g.status=="running"]
        n+=len(rows)
        if tick and (not active or n//tick>(n-len(rows))//tick):
            print("Rollout",n,"moves",len(active),"active",sum(g.status=="advance" for g in games),
                  "wins",len(cache),"states",round(time.time()-t,2),"s",flush=True)
    return games

def summary(records):
    out={}
    for tag in ("all","official","custom"):
        rows=[r for r in records if tag=="all" or LEVELS[r["key"]]["source"]==tag]
        if not rows: continue
        steps=[s for r in rows for s in r["steps"]]
        solved=[r["key"] for r in rows if r["status"]=="advance"]
        out[tag]=dict(n=len(rows),wins=len(solved),rate=len(solved)/len(rows),solved=solved,
                  steps=len(steps),unchanged=sum(not s[3] for s in steps),overrides=sum(s[0]!=s[2] for s in steps))
    return out

def evaluate(policy,manuals,out,split="test",tail=0,seed=4711,temperature=0.,subset=None,label=None,avoid=True):
    path=out/(label or (split+("-tail"+str(tail) if tail else "-full")+".json"))
    ids=keys(split) if subset is None else subset
    if path.is_file():
        records=read_json(path)
        assert [r["key"] for r in records]==ids
    else:
        print("Evaluate",path,"levels",len(ids),"seed",seed,"temperature",temperature,flush=True)
        games=[Game(k,tail,seed) for k in ids]
        run(policy,games,manuals,temperature,avoid,tick=1000)
        records=[g.record() for g in games]
        save(path,records)
        del games
        gc.collect()
    score=summary(records)
    print("Scores",path,json.dumps(score["all"]),flush=True)
    return score
