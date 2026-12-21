"""Freeze train and validation cases. Input features only use the current episode's past."""
from collections import defaultdict,Counter
import hashlib
import random
import numpy as np
from scipy.ndimage import label,find_objects
from inspect_pairs import D,R,PATHS,read,write,run_level,start,move,hx
from visible import witness,img

def differences(before,now):
    mask=before!=now
    ys,xs=np.nonzero(mask)
    spans=[]
    parts,n=label(mask,np.ones((3,3)))
    regions=[]
    for i,box in enumerate(find_objects(parts),1):
        y,x=box
        regions.append((int((parts[box]==i).sum()),y.start,x.start,y.stop-1,x.stop-1))
    for count,y,x,y1,x1 in sorted(regions,key=lambda r:(-r[0],r[1],r[2]))[:6]:
        m=mask[y:y1+1,x:x1+1]
        colors=Counter(zip(before[y:y1+1,x:x1+1][m].tolist(),now[y:y1+1,x:x1+1][m].tolist()))
        transitions=" ".join(f"{a}>{b}({c})" for (a,b),c in colors.most_common(3))
        patch=now[max(0,y-1):min(64,y+5),max(0,x-1):min(64,x+5)]
        snippet="/".join("".join("0123456789abcdef"[i] for i in line) for line in patch)
        spans.append(f"rows {y}-{y1}, cols {x}-{x1}: {transitions}; current patch from ({max(0,y-1)},{max(0,x-1)}): {snippet}")
    return f"Changes since previous observed frame: {len(ys)} cells in {n} regions. Patch colors in hex. "+" | ".join(spans)

def pack(row):
    evidence=witness(row)
    assert evidence
    item=dict(key=row["key"],a=row["a"],b=row["b"],evidence=evidence)
    for side in ("repeat","switch"):
        r=row[side];prev,cur=img(r["prev"]),img(r["board"])
        item[side]=dict(step=r["step"],obs=r["obs"],delta=differences(prev,cur),sha=hx(cur),previous_sha=hx(prev),legal=r["legal"])
    return item

def build_extra():
    from balanced_data import observation
    from prepare_pairs import OLD_FRAMES
    old=read(R.parent/"switch-pairs-sft-v1"/"test.json")
    seen={r[part]["board"] for r in old for part in ("first","second")}
    result=[]
    for k in ("ls20-official-l03","ls20-official-l05"):
        e,grid,ix=start(k);before=None;pool=[]
        for t,act in enumerate(PATHS[k]["actions"]):
            if t and act<=4 and PATHS[k]["actions"][t-1]<=4 and hx(grid) not in seen and hx(grid)!=hx(before):
                a=PATHS[k]["actions"][t-1]
                pool.append(dict(prev=a,action=act,step=t,board=hx(grid),controlled=observation(grid,sorted(e._available_actions),[a],"")))
            before=grid.copy()
            grid,_=move(e,ix,act)
        pairs=[dict(key=k,repeat=r,switch=s) for r in pool for s in pool if r["action"]==r["prev"]==s["prev"]!=s["action"] and r["board"]!=s["board"]]
        used=set()
        for g in run_level((k,pairs)):
            if len(used)>=20:break
            indices={g[s]["step"] for s in ("repeat","switch")}
            if indices & used or not witness(g):continue
            result.append(pack(g));used.update(indices)
    return result

if __name__=="__main__":
    rows=[pack(r) for r in read(D/"candidate_replays.json") if witness(r)]
    rng=random.Random(1210)
    valid_keys={"g50t-official-l02","ls20-official-l02"}
    val=[r for r in rows if r["key"] in valid_keys]
    by=defaultdict(list)
    for r in rows:
        if r["key"] not in valid_keys:by[r["key"]].append(r)
    for v in by.values():rng.shuffle(v)
    train=[]
    while len(train)<32:
        found=False
        for k,v in sorted(by.items()):
            if v and len(train)<32:train.append(v.pop());found=True
        assert found
    assert len(train)==32 and not {r["key"] for r in train}&valid_keys
    extra=build_extra()
    assert not {r["key"] for r in train+val} & {r["key"] for r in extra}
    hashes=[r[s]["sha"] for r in train for s in ("repeat","switch")]
    assert len(set(hashes))==64
    for r in val+extra:assert all(r[s]["sha"] not in hashes for s in ("repeat","switch"))
    write(D/"panel.json",dict(train=train,validation=val,unseen=extra))
    print("Audited panel",len(rows),len(train),len(val),len(extra),flush=True)

