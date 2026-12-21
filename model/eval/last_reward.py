"""Ground natural sentences in observable color transitions. Never called by action selection."""
from collections import Counter, defaultdict
from functools import lru_cache
import re

from world import LEVELS, cache_group, group
from last_history import HORIZON, frame_stats
from perception import KEYS

# Only score a single, unambiguous claim. Multiple clauses and unparsed claims get no bonus.
RULE = re.compile(
    r"after\s+(?:(?:pressing\s+)?([udlrsz])|clicking\s+(?:on\s+)?(?:color\s+|c)(\d{1,2}))"
    r"\s*,\s*(?:color\s+|c)(\d{1,2})\s+"
    r"(moves (?:left|right|up|down)|(?:gains|loses) pixels)\.?", re.I)
EFFECTS=("moves left","moves right","moves up","moves down","gains pixels","loses pixels")


def parse(rule):
    hit=RULE.fullmatch(" ".join(rule.strip().split()))
    if not hit:
        return None
    letter,src,dst,effect=hit.groups()
    if int(dst)>=16 or (src is not None and int(src)>=16):
        return None
    condition=letter.upper() if letter else "click-"+str(int(src))
    return condition,int(dst),effect.lower()


def condition(frame,a):
    return KEYS[a] if a<4096 else "click-"+str(int(frame[(a//64)%64,a%64]))


@lru_cache(maxsize=12000)
def effects(before,after):
    before,after=frame_stats(before),frame_stats(after)
    result=set()
    for c,((a,x,y),(b,u,v)) in enumerate(zip(before,after,strict=True)):
        if a and b:
            if x!=u:result.add((c,"moves right" if u>x else "moves left"))
            if y!=v:result.add((c,"moves down" if v>y else "moves up"))
        if a!=b:result.add((c,"gains pixels" if b>a else "loses pixels"))
    return frozenset(result)


def observation(first,a,last):
    return condition(first,a),effects(first.tobytes(),last.tobytes())


@lru_cache(maxsize=128)
def bank(name,split):
    # Labels use only within-level, nonterminal transitions. No level-change frames.
    frames,meta=cache_group(name)
    db=defaultdict(Counter)
    for i,(key,part,t,a,h,status,legal) in enumerate(meta):
        if part!=split or status!="running":continue
        assert LEVELS[key]["split"]==split and group(key)==name
        assert meta[i+1][:3]==[key,part,t+1]
        cond,true=observation(frames[i],a,frames[i+1])
        r=db[key]
        r[cond]+=1
        r.update((cond,c,e) for c,e in true)
    return dict(db)


@lru_cache(maxsize=8192)
def independent_counts(key,split):
    # A single roll-out never supplies its own independent support.
    total=Counter()
    for other,values in bank(group(key),split).items():
        if other!=key:
            total.update(values)
    return total


def evidence(key,frames,history,rule,split):
    assert split in ("train","test") and LEVELS[key]["split"]==split
    assert len(frames)==len(history)+1
    answer=parse(rule)
    if not answer:
        return dict(parsed=False,local=[0,0],external=[0,0],reward=0.)
    cond,color,effect=answer
    matches=hits=0
    for i in range(max(0,len(history)-HORIZON),len(history)):
        if condition(frames[i],history[i])==cond:
            matches+=1
            hits+=int((color,effect) in effects(frames[i].tobytes(),frames[i+1].tobytes()))
    counts=independent_counts(key,split)
    n=counts[cond]
    positive=counts[answer]
    # Both parts must supply evidence. Require at least two other matching examples.
    score=(hits/matches)*(positive/n) if matches and n>=2 else 0.
    return dict(parsed=True,local=[hits,matches],external=[positive,n],reward=score)


def training_score(e,rule):
    assert e.source=="custom" and LEVELS[e.key]["split"]=="train"
    return evidence(e.key,e.frames,e.history,rule,"train")
