"""Replay expert button pairs and both candidate actions in independent engine instances."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R))
from balanced_data import read,write,start,move,prefix,PATHS,hx,digest
from prepare_pairs import OLD_FRAMES

def encode(grid):
    return np.asarray(grid,dtype=np.uint8).tobytes().hex()

def run_level(item):
    k,groups=item
    selects={r["step"] for g in groups for r in (g["repeat"],g["switch"])}
    e,grid,index=start(k)
    previous=None
    boards={}
    for t,act in enumerate(PATHS[k]["actions"]):
        if t in selects:
            boards[t]=(np.array(previous),np.array(grid),list(e._available_actions))
        previous=grid.copy()
        grid,_=move(e,index,act)
    out=[]
    for g in groups:
        row={"key":k,"a":g["repeat"]["action"],"b":g["switch"]["action"]}
        for side in ("repeat","switch"):
            state=g[side];t=state["step"];prev,cur,legal=boards[t]
            assert hx(cur)==state["board"] and hx(prev)!=hx(cur)
            row[side]=dict(step=t,prev=encode(prev),board=encode(cur),legal=legal,obs=state["controlled"])
            for tag,action in (("correct",state["action"]),("other",row["a"] if side=="switch" else row["b"])):
                env,screen,i=prefix(k,t)
                next_grid,res=move(env,i,action)
                row[side][tag]=dict(grid=encode(next_grid),state=res)
        out.append(row)
    return out

if __name__=="__main__":
    groups=read(R/"matched.json");by=defaultdict(list)
    for g in groups:
        if max(g[k]["action"] for k in ("repeat","switch"))<=4 and "MOUSE" not in g["repeat"]["controlled"].split(". Recent:")[0]:
            by[g["key"]].append(g)
    with ProcessPoolExecutor(5) as p:
        rows=[r for chunk in p.map(run_level,sorted(by.items())) for r in chunk]
    write(D/"candidate_replays.json",rows)
    print("Candidate replays",len(rows),flush=True)

