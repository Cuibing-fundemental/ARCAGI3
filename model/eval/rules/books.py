"""Open rulebook induction using ordered, observable changes from real traces."""
from collections import Counter, defaultdict
import json
import random
from pathlib import Path
import numpy as np
from formatting import KEYS
from make_data import HERE, OUT, SPLIT, load, cue, write

INSTRUCTION="""Infer a compact control manual from chronological excerpts of an anonymous grid game.
Each item shows a control and the visible changes to color masks in the interior. A signed area change is measured in pixels. A shift means the whole mask translated. 'Rearranged' means equal area but nonrigid change. Key names are arbitrary.
Give one line per control, in first appearance order. Pick one frequent, distinctive effect observed for that control in at least two thirds of its uses and more often than for other controls. Prefer a rigid shift on ties. Use only these verbs: shifts left/right/up/down, grows, shrinks, rearranges. For a diagonal shift, use the larger axis, horizontal on a tie. If evidence is weak, write uncertain.
Example format:
key H -> color 3 shifts up (3/4)
click color 7 -> uncertain
Observed steps:"""


def changes(before,after):
    b,e=before[4:60,4:60],after[4:60,4:60]
    out={}
    for color in np.union1d(b,e):
        a=np.argwhere(b==color)
        z=np.argwhere(e==color)
        c=int(color)
        if len(a)!=len(z):
            d=len(z)-len(a)
            out[c]=(f"area {d:+d}","grows" if d>0 else "shrinks")
        elif not np.array_equal(a,z):
            dy,dx=z[0]-a[0]
            if np.all(z-a==z[0]-a[0]):
                direction=("left" if dx<0 else "right") if abs(dx)>=abs(dy) else ("up" if dy<0 else "down")
                out[c]=(f"shift ({dx:+d},{dy:+d})","shifts "+direction)
            else:
                out[c]=("rearranged","rearranges")
    return out


def display(action,letters,colors):
    if action.startswith("key "):
        return "key "+letters[int(action[-1])-1]
    if action.startswith("click color"):
        return "click color "+str(colors[int(action.split()[-1])])
    return action


def evidence(records):
    freq=defaultdict(Counter)
    total=Counter()
    overall=Counter()
    for ctrl,events in records:
        total[ctrl]+=1
        for item in events:
            freq[ctrl][item]+=1
            overall[item]+=1
    answers={}
    for ctrl,n in total.items():
        scores=[]
        for item,hits in freq[ctrl].items():
            color,verb=item
            margin=hits*(len(records)-n)-(overall[item]-hits)*n
            if hits*3>=n*2 and margin>0:
                scores.append((margin,verb.startswith("shifts"),hits,-color,verb))
        if scores:
            margin,_,hits,negcolor,verb=max(scores)
            answers[ctrl]=[-negcolor,verb,hits,n]
        else:
            answers[ctrl]=None
    return answers


def describe(ctrl,ev):
    return ctrl+" -> "+(f"color {ev[0]} {ev[1]} ({ev[2]}/{ev[3]})" if ev else "uncertain")


def build(path):
    source,g=path.stem.split("-")
    split=SPLIT[g]
    train=split=="train"
    if source=="custom" and not train:
        return []
    frames,meta=load(path)
    rng=random.Random(f"books-12/{path.stem}")
    effects={}
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    blocked={r[4] for r in meta if r[1]=="support"}
    for i,(lev,s,t,a,h,status) in enumerate(meta):
        if status!="running":
            continue
        if not train and s=="test" and (h in blocked or meta[i+1][4] in blocked):
            continue
        effects[i]=changes(frames[i],frames[i+1])
        for kind,key in cue(a,frames[i]):
            groups["support" if train else s][kind][key].append(i)
    rows=[]
    seen=set()
    for _ in range(500):
        kinds=[]
        for kind,targets in groups["support"].items():
            eligible=[key for key,ids in targets.items() if len(ids)>=3 and (train or len(groups["test"][kind][key])>=2)]
            if len(eligible)>=2:
                kinds.extend([(kind,eligible)]*(5 if kind=="action" else 1))
        if not kinds:
            break
        kind,eligible=rng.choice(kinds)
        chosen=rng.sample(eligible,rng.randint(2,min(len(eligible),4)))
        n=rng.choice([3,4,5]) if len(chosen)<4 else 3
        sampled=sorted((i,k) for k in chosen for i in rng.sample(groups["support"][kind][k],min(n,len(groups["support"][kind][k]))))
        signature=tuple(i for i,_ in sampled)
        if signature in seen:
            continue
        colors=list(range(16))
        if train and rng.random()<.85:
            rng.shuffle(colors)
        letters=rng.sample(KEYS,len(KEYS))
        lines=[]
        facts=[]
        levels={}
        for i,k in sampled:
            ctrl=display(k,letters,colors)
            info=sorted((colors[c],v) for c,v in effects[i].items())
            desc=", ".join(f"c{c} {v[0]}" for c,v in info) or "no visible change"
            level=levels.setdefault(meta[i][0],len(levels)+1)
            lines.append(f"L{level} step {meta[i][2]+1} {ctrl}: {desc}")
            facts.append((ctrl,[(c,v[1]) for c,v in info]))
        gold=evidence(facts)
        if not any(gold.values()) and rng.random()<.94:
            continue
        answer="\n".join(describe(k,v) for k,v in gold.items())
        user=INSTRUCTION+"\n"+"\n".join(lines)
        if len(user)+len(answer)>2200:
            continue
        seen.add(signature)
        held={}
        if not train:
            for k in chosen:
                held[display(k,letters,colors)]=groups["test"][kind][k]
        rows.append(dict(id=f"{path.stem}-book-{len(rows):03}",source=source,game=g,kind="book",
                         prompt=user,answer=answer,gold=gold,held=held,support=list(signature),facts=facts))
        if len(rows)>=(60 if train else 6):
            break
    return rows


if __name__=="__main__":
    results=defaultdict(list)
    for p in sorted((HERE/"cache").glob("*.npz")):
        part=build(p)
        if part:
            results[SPLIT[part[0]["game"]]]+=part
            print(p.stem,len(part),flush=True)
    for split,rows in results.items():
        write("books-"+split,rows)
    rng=random.Random(4711)
    panels=[json.loads(l) for l in (OUT/"train.jsonl").read_text().splitlines()]
    write("mixed",results["train"]+rng.sample(panels,768))
