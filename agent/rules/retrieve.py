"""Known-family lookup using only trajectory signatures. No text labels or game ID in a query."""
from collections import Counter,defaultdict
import sys
import json
import numpy as np
from make_data import HERE,OUT,load
from known import GUIDE
from prepare_inputs import rows


def unit(a):
    flat=np.array(a,dtype=np.float32).ravel()
    return flat/max(1e-8,float(np.linalg.norm(flat)))


def signature(frames,meta,ids):
    im=frames[ids[0]]
    # Visual layout, boundary strips, patch color distribution, local
    # adjacencies and action usage. Each block has unit norm.
    masks=(np.arange(16)[:,None,None]==im)
    counts=masks.sum((1,2))
    edges=np.stack([im[:4],im[-4:],im.T[:4],im.T[-4:]])
    area=masks.reshape(16,8,8,8,8).sum((2,4))
    transitions=Counter()
    acts=np.zeros(8)
    clicks=np.zeros(16)
    for i in ids:
        a=meta[i][3]
        acts[6 if a>=4096 else a]+=1
        if a>=4096:
            clicks[frames[i,a//64%64,a%64]]+=1
        if meta[i][-1]=="running":
            first=frames[i].astype(int)
            after=frames[i+1]
            diff=first!=after
            transitions.update(np.unique((16*first+after)[diff]).tolist())
    neighbors=np.zeros(256)
    for a in [im.astype(int),im.T.astype(int)]:
        x,y=a[1:],a[:-1]
        neighbors+=np.bincount((16*x+y)[x!=y],minlength=256)
    edge_counts=np.stack([np.bincount(z.ravel(),minlength=16) for z in edges])
    motions=np.array([transitions[j] for j in range(256)])
    parts=[np.sqrt(counts),np.log1p(counts),np.sqrt(edge_counts),np.sqrt(area),np.sqrt(neighbors),
           np.sqrt(motions),np.sqrt(acts),np.sqrt(clicks)]
    return unit(np.concatenate(list(map(unit,parts))))


def index():
    refs=[]
    for path in sorted((HERE/"cache").glob("official-*.npz")):
        f,m=load(path)
        episodes=defaultdict(list)
        for i,r in enumerate(m):
            if r[1]=="support":
                episodes[r[0]].append(i)
        for key,ids in episodes.items():
            refs.append((path.stem.split("-")[1],key,signature(f,m,ids)))
    return refs


def rank(query,refs,exclude=None):
    score=defaultdict(list)
    for g,key,v in refs:
        if key!=exclude:
            score[g].append(float(v@query))
    return sorted([(float(np.mean(sorted(s,reverse=True)[:2])),g) for g,s in score.items()],reverse=True)


def nearest(frames,meta,eps,refs):
    query=unit(np.mean([signature(frames,meta,ids) for ids in eps],0))
    return rank(query,refs)


def assist(query,guess):
    # Earlier levels contain observations, never the manual itself.
    ref=next(x for x in rows("guide-train") if x["game"]==guess)
    return GUIDE+"\n"+query.removeprefix(GUIDE+"\n")+"\n"+ref["prompt"].removeprefix(GUIDE+"\n")


def prepare():
    refs=index()
    correct=sum(g==rank(v,refs,key)[0][1] for g,key,v in refs)
    print("Support-only leave-one-level-out",correct,len(refs))
    if "--blind" not in sys.argv:
        return
    outputs=[]
    details={}
    for i,r in enumerate(rows("guide-test")):
        f,m=load(HERE/"cache"/f'official-{r["game"]}.npz')
        keys={m[t][0] for t in r["used"]}
        eps=[[j for j,row in enumerate(m) if row[0]==key] for key in sorted(keys)]
        ranking=nearest(f,m,eps,refs)
        guess=ranking[0][1]
        id_=f"assist-{i:04d}"
        details[id_]=dict(true=r["game"],nearest=guess,levels=sorted(keys),rank=ranking[:3])
        outputs.append(dict(id=id_,prompt=assist(r["prompt"],guess)))
    print("Held-out retrieval",sum(x["true"]==x["nearest"] for x in details.values()),len(outputs))
    (OUT/"anonymous"/"assist.jsonl").write_text("".join(json.dumps(r)+"\n" for r in outputs))
    (HERE/"results"/"retrieval.json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    prepare()
