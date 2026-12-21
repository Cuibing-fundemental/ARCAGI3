"""Training-only labels and exact marginal rewards for a maximum-handoff curriculum."""
from collections import Counter
from math import sqrt
from random import Random
from reach4_history import Player,LETTERS,pick
from reach4_metric import score
from reach4_core import ROOT,SEED,read_json,sha
from world import LEVELS,DS,keys,digest
from last_reward import parse,independent_counts

TRAIN=ROOT/"training"
REPLICAS=6
TEMPERATURE=1.12
RULE_TEMP=1.0
GROUPS=8
MAX_K=10


def rule_target(key,q,h):
    """A target uses already observed events plus other training levels only."""
    assert LEVELS[key]["split"]=="train"
    other=independent_counts(key,"train")
    quality=[]
    for rule in q.rules:
        spec=parse(rule)
        if not spec:
            quality.append(0.)
            continue
        cond,c,kind=spec
        h1=h.hits[cond][c,kind]
        n1=h.by_trigger[cond]
        h2=other[spec]
        n2=other[cond]
        assert 0<h1<=n1 and 0<=h2<=n2
        value=(h1/n1)*(h2/n2) if n2>=2 else 0.
        quality.append(value)
    return [i for i,x in enumerate(quality) if x==max(quality)],quality


def demonstrations():
    labels={(r["key"],r["t"]):r for r in read_json(DS/"labels_train.json")}
    assert len(labels)==3602
    meta=Counter()
    samples=[]
    for key in keys("train"):
        level=LEVELS[key]
        path=level["path"]
        p=Player(key)
        for t,move in enumerate(path):
            q=p.ask()
            k=len(path)-t
            label=labels[key,t]
            goals=label["same"]
            best,values=rule_target(key,q,p.stream)
            if len(best)<len(values) and max(values)>0:
                samples.append(dict(task="rule",key=key,t=t,question=q.rule_prompt,
                    choices=LETTERS[:len(q.rules)],target=[LETTERS[i] for i in best],weight=.5,
                    penalty=[0.]*len(values),quality=values))
                meta["rules"]+=1
            if goals:
                assert all(c in q.options for c in goals)
                previous=p.e.history[-1] if p.e.history else None
                switch=previous is not None and previous!=move
                # Increase frequency of terminal, short-level and action-switch states.
                gain=(score(len(path),k)-score(len(path),k-1))/10
                weight=1.+min(gain,2.)+int(k<=5)+int(k==1)+.5*switch
                samples.append(dict(task="move",key=key,t=t,question=q.decision(best[0]),
                    choices="".join(q.options),target=goals,weight=weight,penalty=q.penalty))
                meta["actions"]+=1
                meta[level["source"]]+=1
                meta["close"]+=int(k<=5)
                meta["last"]+=int(k==1)
            else:meta["not_in_menu"]+=1
            p.play(move)
            assert digest(p.e.grid)==label["after"]
        assert p.e.status=="advance"
    assert meta["actions"]==3335 and meta["not_in_menu"]==267
    return samples,dict(meta)


def curriculum():
    batches=[]
    rng=Random(SEED)
    for k in range(1,MAX_K+1):
        names=[key for key in keys("train") if len(LEVELS[key]["path"])>=k]
        rng.shuffle(names)
        batches.extend([k,names[i:i+GROUPS]] for i in range(0,len(names),GROUPS))
    assert sum(len(group) for k,group in batches)==1744
    return batches


def credit(m,k,prior,wins):
    """A common within-start scale is exactly the gain over the longest prior sampled win."""
    assert 0<=prior<k<=m and len(wins)==REPLICAS
    extra=(score(m,k)-score(m,prior))/10.
    assert extra>0
    total=sum(wins)
    advantages=[extra*(w-(total-w)/(len(wins)-1)) for w in wins]
    assert abs(sum(advantages))<1.e-8
    return extra,advantages


def from_start(key,k):
    assert LEVELS[key]["split"]=="train" and 1<=k<=min(MAX_K,len(LEVELS[key]["path"]))
    player=Player(key)
    for a in LEVELS[key]["path"][:-k]:player.play(a)
    return player
