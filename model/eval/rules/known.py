"""Build a separate known-game summary task from support levels and human notes."""
from collections import defaultdict
import json
import random
from pathlib import Path
import numpy as np
from books import changes
from make_data import OUT, HERE, load, write

GUIDE="""Identify the likely game mechanics from this anonymous ARC-AGI-3 play log. Use your learned knowledge of the public games. Summarize the likely goal, objects and rules in English under Goal, Objects, Rules. This is a game-level hypothesis. Some mechanics may only appear later. Do not give an action plan.
Each episode starts with color:pixel-count entries. Lines show a sampled action and visible color changes. The numbers after c are color indices. x increases right, y increases down. Clear marks the last action of a successful level."""


def control(a,frame):
    if a<4096:
        return ["reset","up","down","left","right","action","auxiliary","undo"][a]
    x,y=a%64,a//64%64
    return f"click c{frame[y,x]} at {x},{y}"


def describe(frames,meta,i):
    row=meta[i]
    a=control(row[3],frames[i])
    if row[-1]=="advance":
        return a+" -> clear"
    events=changes(frames[i],frames[i+1])
    seq=[f"c{c} {v[0]}" for c,v in sorted(events.items(),key=lambda kv:("shift" not in kv[1][0],kv[0]))]
    return a+" -> "+(", ".join(seq[:5]) or "no interior change")


def trace(frames,meta,episodes,rng,steps=6):
    parts=[GUIDE]
    used=[]
    for ids in episodes:
        first=ids[0]
        counts=np.bincount(frames[first].ravel())
        palette=" ".join(f"{i}:{n}" for i,n in enumerate(counts) if n)
        parts.append("Episode. Palette "+palette)
        selected=sorted(rng.sample(ids[:-1],min(len(ids)-1,steps-1)))+[ids[-1]]
        used.extend([first]+selected)
        parts.extend(describe(frames,meta,i) for i in selected)
    return "\n".join(parts),used


def reference(entries):
    return "\n".join(k+": "+v for k,v in zip(("Goal","Objects","Rules"),entries))


def prepare():
    facts=json.loads((HERE/"knowledge.json").read_text())
    known_train=[]
    known_test=[]
    for g,entries in facts.items():
        frames,meta=load(HERE/"cache"/f"official-{g}.npz")
        groups=defaultdict(lambda:defaultdict(list))
        for idx,(lev,part,*_) in enumerate(meta):
            groups[part][lev].append(idx)
        assert not set(groups["support"]) & set(groups["test"])
        train_frames={r[4] for r in meta if r[1]=="support"}
        test_frames={r[4] for r in meta if r[1]=="test"}
        assert not train_frames & test_frames, g
        for part,n,dst in (("support",24,known_train),("test",1,known_test)):
            rng=random.Random("guide-23/"+g+"/"+part)
            pool=list(groups[part].values())
            seen=set()
            for i in range(n):
                count=(1 if i%3==1 else 2) if part=="support" else 2
                for _ in range(40):
                    episodes=rng.sample(pool,count) if part=="support" else [pool[0],pool[-1]]
                    user,used=trace(frames,meta,episodes,rng,steps=(rng.randint(4,7) if part=="support" else 6))
                    if user not in seen:
                        break
                if user in seen:
                    continue
                seen.add(user)
                dst.append(dict(id=f"official-{g}-guide-{part}-{i:02}",kind="guide",game=g,
                                prompt=user,answer=reference(entries),used=used))
    assert len(known_test)==25
    write("guide-train",known_train)
    write("guide-test",known_test)
    # The specialist starts independently from the base. Auxiliary examples use only custom games.
    replay=[]
    rng=random.Random(4711)
    for name in ["books-train","train"]:
        raw=[json.loads(l) for l in (OUT/(name+".jsonl")).read_text().splitlines()]
        pool=[r for r in raw if r["source"]=="custom"]
        replay+=rng.sample(pool,144)
    write("guide-mix",known_train+replay)
    print("Maximum prompt characters",max(len(r["prompt"]) for r in known_train))
    print("The specialist must start from the original base model.")


if __name__=="__main__":
    prepare()
