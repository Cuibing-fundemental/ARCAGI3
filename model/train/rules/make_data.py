"""Mine paired observation panels. The validation and test labels never select features."""
import collections
import hashlib
import itertools
import json
import random
from pathlib import Path
import numpy as np
from formatting import KINDS, KEYS, prompt, target

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
TRAIN = "cd82 cn04 ft09 lp85 ls20 s5i5 sb26 sk48 sp80 vc33".split()
DEV = "ar25 r11l tr87".split()
TEST = "bp35 dc22 g50t ka59 lf52 m0r0 re86 sc25 su15 tn36 tu93 wa30".split()
SPLIT = {g:s for s, games in zip(("train","dev","test"), (TRAIN,DEV,TEST)) for g in games}
assert len(SPLIT)==25 and len(TRAIN)+len(DEV)+len(TEST)==25


def load(path):
    with np.load(path) as f:
        return f["frames"],json.loads(str(f["meta"]))


def observations(frames, meta):
    n = len(meta)
    # Ignore the outermost four pixels on every side to reduce HUD shortcuts.
    interior = frames[:,4:60,4:60]
    stats = {}
    masks = []
    for c in np.unique(interior):
        color = f"color {c}"
        mask = interior==c
        size = mask.sum((1,2))
        if (size[[i for i,r in enumerate(meta) if r[1]=="support"]]>0).sum()<2:
            continue
        stats[color+" area"] = size
        for axis,k in (("x",1),("y",2)):
            counts = mask.sum(k)
            stats[f"{color} mean {axis}"] = np.rint(counts @ np.arange(4,60) / size.clip(min=1)).astype(int)
            stats[f"{color} occupied {axis} coordinates"] = (counts>0).sum(1)
        masks.append((color,mask,size))
    effect, obj, goal = {}, {}, {}
    after = np.minimum(np.arange(n)+1,n-1)
    for name,mask,size in masks:
        obj[name]=np.sum(mask!=mask[after],axis=(1,2))
        for key in [k for k in stats if k.startswith(name+" ")]:
            v=stats[key].copy()
            if "mean" in key:
                v[size==0]=-999
            effect[key] = v
            goal[key] = v
    for (a,_,sa),(b,_,sb) in itertools.combinations(masks,2):
        delta = sum(abs(stats[a+" mean "+k]-stats[b+" mean "+k]) for k in ("x","y"))
        goal[a+" to "+b+" center L1 distance"] = np.where((sa>0)&(sb>0),delta,-999)
    return dict(effect=effect,object=obj,goal=goal)


def cue(a, grid):
    if a<4096:
        return [("action",f"key {a}")]
    x,y=a%64,(a//64)%64
    return [("action",f"click color {grid[y,x]}"),
            ("side","click "+("left half" if x<32 else "right half")),
            ("height","click "+("top half" if y<32 else "bottom half")),
            ("quadrant",f"click quadrant {1+x//32+2*(y//32)}")]


def collect(frames, meta, train):
    levels=collections.defaultdict(list)
    for i,r in enumerate(meta):
        levels[r[0]].append(i)
    blocked = {r[4] for r in meta if r[1]=="support"}
    group = {}
    for level,ids in levels.items():
        side="support" if train else meta[ids[0]][1]
        accepted=[i for i in ids if side=="support" or (meta[i][4] not in blocked and (meta[i][-1]=="advance" or meta[i+1][4] not in blocked))]
        if not accepted:
            continue
        d = collections.defaultdict(lambda:collections.defaultdict(list))
        for i in accepted:
            if meta[i][-1]=="running":
                for category,c in cue(meta[i][3], frames[i]):
                    d[category][c].append(i)
        for cat,sub in d.items():
            for a,b in itertools.combinations(sorted(sub),2):
                key=(a,b)
                group.setdefault(key,collections.defaultdict(list))[side].append((sub[a],sub[b]))
        if len(accepted)>=2 and ids[-1] in accepted:
            group.setdefault(("Win","Live"),collections.defaultdict(list))[side].append(([ids[-1]],accepted[:-1]))
    return group


def sample_pairs(levels, rng, goal, train, test=False):
    pairs=[]
    for left,right in levels:
        if goal:
            # Draw several controls per positive when building evaluation sets.
            amount=min(len(right), 6 if test else 1)
            pairs.extend((left[0],j) for j in rng.sample(right,amount))
        else:
            x,y=left.copy(),right.copy()
            rng.shuffle(x)
            rng.shuffle(y)
            pairs.extend(zip(x,y))
    rng.shuffle(pairs)
    if test:
        return pairs
    if goal:
        return pairs[:rng.randint(3,6) if train else 6]
    return pairs[:rng.randint(4,8)]


def encode(kind, names, feats, pairs, swapped, labels, rng):
    rows=[]
    for i,j in pairs:
        def line(idx):
            return " ".join(str(feats[k][idx])+(">"+str(feats[k][idx+1]) if kind=="effect" else "") for k in names)
        a,b = (j,i) if swapped else (i,j)
        parts=[f"{labels[0]}: {line(a)}",f"{labels[1]}: {line(b)}"]
        rng.shuffle(parts)
        rows.append(" | ".join(parts))
    return rows


def build(path):
    source,game=path.stem.split("-")
    split=SPLIT[game]
    train=split=="train"
    if source=="custom" and not train:
        return []
    frames,meta=load(path)
    feats=observations(frames,meta)
    groups=collect(frames,meta,train)
    records=[]
    for kind in KINDS:
        rng=random.Random(f"rule-study-47/{path.stem}/{kind}")
        goal=kind=="goal"
        data=feats[kind]
        all_names=list(data)
        values=np.array(list(data.values()),dtype=np.int32)
        valid=values!=-999
        if kind=="effect":
            valid=valid & np.roll(valid,-1,axis=1)
            values=np.roll(values,-1,axis=1)-values
        possible=[k for k,v in groups.items() if goal==(k[0]=="Win") and
                  sum(min(len(x),len(y)) for x,y in v["support"])>=3 and
                  (train or v["test"])]
        seen=set()
        quota=(72 if kind!="goal" else 48) if train else (20 if split=="test" else 14)
        for trial in range(1200):
            if not possible or len(seen)>=quota:
                break
            key=rng.choice(possible)
            grp=groups[key]
            sup=sample_pairs(grp["support"],rng,goal,train)
            if len(sup)<3:
                continue
            i,j=np.array(sup).T
            diffs=np.sign(values[:,i]-values[:,j])
            margins=diffs.sum(axis=1)
            usable=np.flatnonzero(valid[:,i].all(1)&valid[:,j].all(1))
            # The selected rule must distinguish the groups in demonstrations.
            good=[int(k) for k in usable if abs(margins[k])>=max(2,0.6*len(sup))]
            if not good:
                continue
            best=rng.choice(good)
            others=[int(k) for k in usable if abs(margins[k])<abs(margins[best])
                    and (values[k,i].std()+values[k,j].std()>0 or np.any(diffs[k]))]
            if len(others)<2:
                others=[int(k) for k in usable if abs(margins[k])<abs(margins[best])]
            if len(others)<2:
                continue
            ids=[best]+rng.sample(others,2)
            rng.shuffle(ids)
            names=[all_names[k] for k in ids]
            signature=(key,tuple(sorted(names)),tuple(sorted(sup)) if train else ())
            if signature in seen:
                continue
            # Only support-derived features and the existence of test cues determine eligibility.
            test=sample_pairs(grp["test"],rng,goal,train,True) if not train else []
            if not train:
                # Eligibility is based only on the pre-action state. An absent
                # post-action centroid yields an uninformative tie for that channel.
                test=[(a,b) for a,b in test if all(data[n][a]!=-999 and data[n][b]!=-999 for n in names)]
                if not test:
                    continue
            seen.add(signature)
            letters=rng.sample(KEYS,len(KEYS))
            def rename(c):
                return "key "+letters[int(c[-1])-1] if c.startswith("key") else c
            reverse=bool(rng.getrandbits(1)) if not goal else False
            labels=list(map(rename,key))
            if reverse:
                labels.reverse()
                sup=[(b,a) for a,b in sup]
                test=[(b,a) for a,b in test]
            rows=encode(kind,names,data,sup,False,labels,rng)
            col=ids.index(best)
            sign=int(np.sign(margins[best]))*(-1 if reverse else 1)
            wins=int((diffs[best]==np.sign(margins[best])).sum())
            answer=target(kind,names,labels,col,sign,wins,len(i))
            obj=dict(id=f"{path.stem}-{kind}-{len(seen):03}",game=game,source=source,kind=kind,
                     names=names,labels=labels,rows=rows,answer=answer,support=sup,cues=key,reverse=reverse,
                     margins=[int(margins[k])*(-1 if reverse else 1) for k in ids],test=test)
            if test:
                a,b=np.array(test).T
                outcomes=np.where(valid[:,a]&valid[:,b], np.sign(values[:,a]-values[:,b]),0)
                obj["outcomes"]=outcomes[ids].tolist()
            records.append(obj)
    return records


def write(name, records):
    f=OUT/(name+".jsonl")
    f.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records))
    print(name,len(records),hashlib.sha256(f.read_bytes()).hexdigest())


def main():
    OUT.mkdir(exist_ok=True)
    splits=collections.defaultdict(list)
    for p in sorted((HERE/"cache").glob("*.npz")):
        rows=build(p)
        if rows:
            splits[SPLIT[rows[0]["game"]]]+=rows
            print(p.stem,collections.Counter(r["kind"] for r in rows),flush=True)
    for split,rows in splits.items():
        assert set(r["game"] for r in rows)=={g for g,s in SPLIT.items() if s==split}
        write(split,rows)
    (OUT/"split.json").write_text(json.dumps(SPLIT,indent=2))


if __name__=="__main__":
    main()
