"""Paired interventions on identical held-out states, supplementary only."""
from collections import defaultdict, Counter
import hashlib
import json
import multiprocessing as mp
import random
import numpy as np
from replay import b
from make_data import TEST, HERE, OUT, cue, load


def alternate(action,condition,grid):
    if action>=4096 and condition.startswith("click color"):
        x,y=b.decode_click(action)
        matches=np.argwhere(grid==int(condition.split()[-1]))
        if not len(matches):
            return None
        row,col=matches[np.argmin(((matches-[y,x])**2).sum(1))]
        action=b.encode_click(int(col),int(row))
    assert condition in dict(cue(action,grid)).values()
    return action


def compare(kind,name,grid,a,b):
    base,one,two=[x[4:60,4:60]==int(name.split()[1]) for x in (grid,a,b)]
    if kind=="object":
        delta=int(np.count_nonzero(base!=one))-int(np.count_nonzero(base!=two))
    elif name.endswith(" area"):
        delta=int(one.sum())-int(two.sum())
    elif "occupied" in name:
        axis=0 if " x " in name else 1
        delta=int(one.any(axis).sum())-int(two.any(axis).sum())
    elif "mean" in name:
        if not (one.any() and two.any()):
            return 0
        axis=1 if name.endswith(" x") else 0
        delta=round(float(np.argwhere(one)[:,axis].mean())+4)-round(float(np.argwhere(two)[:,axis].mean())+4)
    else:
        raise ValueError(name)
    # The initial measurement cancels for both signed changes.
    return int(np.sign(delta))


def verify(game):
    frames,meta=load(HERE/"cache"/f"official-{game}.npz")
    req=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    audit=Counter()
    for line in (OUT/"test.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["game"]!=game or r["kind"]=="goal":
            continue
        conditions=r["cues"][::-1] if r["reverse"] else r["cues"]
        seen=set()
        pairs=r["test"].copy()
        rng=random.Random("branches-141/"+r["id"])
        rng.shuffle(pairs)
        for i,j in pairs[:4]:
            for side,(x,y) in enumerate(((i,j),(j,i))):
                key,split,t,a,h,status=meta[x]
                assert split=="test" and status=="running"
                if h in seen:
                    continue
                seen.add(h)
                alt=alternate(meta[y][3],conditions[1-side],frames[x])
                audit["requested"]+=1
                if alt is None:
                    audit["missing_cue"]+=1
                    continue
                assert alt!=a
                req[key][t][alt].append((x,side,r))
    reports=[]
    for split,key,eng,grid,actions,_ in b.snapshots("official",game):
        if key not in req:
            continue
        assert split=="test"
        level=eng.level_index
        for t,a in enumerate(actions):
            if t in req[key]:
                for alt,items in req[key][t].items():
                    assert (6 if alt>=4096 else alt) in eng._available_actions
                    state=b.digest(grid)
                    branch,status=b.branch_step(eng,alt,"official",level)
                    audit["unique_branches"]+=1
                    if status!="running":
                        audit["terminal"]+=len(items)
                        continue
                    for idx,side,r in items:
                        assert meta[idx][3]==a and state==meta[idx][4]
                        natural=frames[idx+1]
                        first,second=(branch,natural) if side else (natural,branch)
                        signs=[compare(r["kind"],name,grid,first,second) for name in r["names"]]
                        reports.append(dict(id=r["id"],frame=state,level=key,step=t,actual=a,other=alt,
                                            alternate_first=bool(side),after=b.digest(branch),
                                            recorded_after=b.digest(natural),outcomes=signs))
                        audit["scored"]+=1
            grid,status=b.run_step(eng,a,"official",level)
            if t in req[key]:
                idx=next(iter(req[key][t].values()))[0][0]
                assert b.digest(grid)==meta[idx+1][4] and status=="running"
            if t==max(req[key]):
                break
    assert audit["requested"]==audit["missing_cue"]+audit["terminal"]+audit["scored"]
    return game,dict(audit),reports


if __name__=="__main__":
    out={}
    with mp.get_context("fork").Pool(3,maxtasksperchild=1) as pool:
        for g,tally,rows in pool.imap(verify,TEST):
            out[g]=dict(stats=tally,rows=rows)
            print(g,tally,flush=True)
    json_data=json.dumps(out,separators=(",",":"))
    name=OUT/"branches.json"
    if name.exists():
        assert name.read_text()==json_data
    else:
        name.write_text(json_data)
    print("Verified",hashlib.sha256(json_data.encode()).hexdigest())
