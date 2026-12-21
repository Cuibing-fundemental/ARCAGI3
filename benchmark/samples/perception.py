"""Observable visual state, training-only retrieval, and click proposals."""
from collections import Counter
from functools import lru_cache
import numpy as np
from world import DS, cache_group, group, save
from induction import render

CLICKS="ABCEFGHIJKMNOPQT"
KEYS={1:"U",2:"D",3:"L",4:"R",5:"S",7:"Z"}
N_TAPS=12
DX=np.array([0]+[j*r for r in (1,2,4,7) for i,j in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]])
DY=np.array([0]+[i*r for r in (1,2,4,7) for i,j in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]])
X,Y=np.meshgrid(np.arange(64),np.arange(64))
X=X.ravel()
Y=Y.ravel()

def patch(g,x,y):
    return np.pad(g,7,constant_values=16)[np.asarray(y)[...,None]+7+DY,np.asarray(x)[...,None]+7+DX]

def action_text(a):
    return KEYS[a] if a<4096 else f"({a%64},{a//64%64})"

def state_text(g,old):
    v=g.ravel()
    n=np.bincount(v,minlength=16)
    x=np.rint(np.bincount(v,weights=X,minlength=16)/n.clip(1)).astype(int)
    y=np.rint(np.bincount(v,weights=Y,minlength=16)/n.clip(1)).astype(int)
    board=" ".join(f"{i}:{n[i]}@{x[i]},{y[i]}" for i in np.flatnonzero(n))
    if old is None: return board,"start"
    delta=v!=old.ravel()
    if not delta.any(): return board,"unchanged"
    diff=Counter(zip(old.ravel()[delta].tolist(),v[delta].tolist()))
    terms=" ".join(f"{a}>{b}x{v}" for (a,b),v in diff.most_common(4))
    return board,terms+f" near {round(X[delta].mean())},{round(Y[delta].mean())}"

def gridmask(g):
    return g[3:61,3:61].tobytes()

def exemplar(g):
    return g[2:63:3,2:63:3].reshape(-1)

class Library:
    def __init__(self,name):
        frames,meta=cache_group(name)
        keep=[i for i,m in enumerate(meta) if m[1]=="train"]
        self.meta=[meta[i] for i in keep]
        assert all(m[1]=="train" for m in self.meta)
        self.frames=frames[keep]
        self.ids=np.array([r[0] for r in self.meta])
        self.boards=np.stack([exemplar(g) for g in self.frames])
        self.t=np.array([r[2] for r in self.meta])
        self.actions=np.array([r[3] for r in self.meta])
        self.last=np.where(self.t>0,np.roll(self.actions,1),-1)
        self.clicks=np.flatnonzero(self.actions>=4096)
        self.pattern=np.array([patch(self.frames[i],a%64,a//64%64) for i in self.clicks for a in [self.actions[i]]],dtype=np.uint8)
        self.real_paths={}
        for key,s,t,a,*_ in self.meta:
            self.real_paths.setdefault(key,[]).append(a)

    def taps(self,g,active):
        flags=active[self.clicks]
        if not flags.any():
            bins=np.bincount(g.ravel(),minlength=16)
            lst=[]
            for col in np.argsort(bins):
                if bins[col]:
                    ids=np.flatnonzero(g.ravel()==col)
                    lst.append(int(ids[len(ids)//2])+4096)
            return lst[:N_TAPS] or [6176]
        idx=self.clicks[flags]
        ref=self.actions[idx]-4096
        templates=self.pattern[flags]
        # Evaluate where demonstration patches match the current screen.
        # Multiple click exemplars with different coordinates may share a patch.
        p=np.pad(g,7,constant_values=16)
        cols=np.unique(templates[:,0])
        coords=np.flatnonzero(np.isin(g.ravel(),cols))
        if not len(coords): return sorted(set((ref+4096).tolist()))[:N_TAPS]
        scores=np.full(4096,-1e5,np.float32)
        for c in cols:
            ids=coords[g.ravel()[coords]==c]
            if not len(ids): continue
            mask=templates[:,0]==c
            pat=templates[mask]
            pos=ref[mask]
            unique,first,count=np.unique(np.c_[pos,pat],axis=0,return_index=True,return_counts=True)
            # A bounded number of distinctive templates keeps inference predictable.
            which=np.argsort(-count,kind="stable")[:48]
            choose=first[which]
            tx,ty=X[pos[choose]],Y[pos[choose]]
            ts=pat[choose]
            for start in range(0,len(ids),512):
                sub=ids[start:start+512]
                x,y=X[sub],Y[sub]
                samples=p[y[:,None]+7+DY,x[:,None]+7+DX]
                matches=(samples[:,None,:]==ts[None,:,:]).sum(2)
                dist=abs(x[:,None]-tx)+abs(y[:,None]-ty)
                vals=matches-0.12*np.minimum(dist,26)+0.65*np.log1p(count[which])+1.5*(dist==0)
                scores[sub]=vals.max(1)
        if scores.max()<-100: return sorted(set((ref+4096).tolist()))[:N_TAPS]
        # Non-maximum suppression makes room for several objects of the same color.
        result=[]
        for _ in range(N_TAPS):
            k=int(scores.argmax())
            if scores[k]<-100: break
            result.append(4096+k)
            x,y=k%64,k//64
            yy,xx=slice(max(0,y-3),y+4),slice(max(0,x-3),x+4)
            view=scores.reshape(64,64)[yy,xx]
            view[g[yy,xx]==g[y,x]]=-1e5
        return result

    def build(self,key,g,legal,hist,old):
        mask=self.ids!=key
        assert mask.any()
        ids={KEYS[a]:a for a in legal if a!=6}
        if 6 in legal:
            ids.update(zip(CLICKS,self.taps(g,mask)))
        assert ids and len(ids)==len(set(ids.values()))
        # Prefix retrieval excludes the current level even during training.
        d=np.mean(self.boards!=exemplar(g),axis=1)
        n=len(hist)
        dist=d+0.035*np.minimum(abs(n-self.t),5)+0.055*(self.last!=(hist[-1] if n else -1))
        dist[~mask]=999
        top=np.argsort(dist,kind="stable")[:5]
        assert np.all(mask[top])
        refs=[]
        seen=set()
        for i in top:
            k,_,t,a,*_=self.meta[i]
            if k in seen: continue
            path=self.real_paths[k]
            refs.append(" ".join(action_text(z) for z in path[t:t+4]))
            seen.add(k)
            if len(refs)==2: break
        board,delta=state_text(g,old)
        display=" ".join(f"{c}={action_text(a)}c{g[a//64%64,a%64]}" if a>=4096 else c for c,a in ids.items())
        past=" ".join(action_text(a) for a in hist[-9:]) or "none"
        obs=(f"Colors count@x,y: {board}\nRecent: {past}. Change: {delta}.\n"
             f"Other levels from similar screens: {' | '.join(refs)}.\nLegal: {display}\nMove:")
        return dict(obs=obs,options=ids,nearest=int(self.actions[top[0]]))

@lru_cache(None)
def library(name):
    return Library(name)

def build(key,frames,history,legal):
    return library(group(key)).build(key,frames[-1],legal,history,frames[-2] if history else None)

def candidate(record,a):
    if a<4096: return KEYS[a]
    taps=[(abs(a%64-z%64)+abs((a//64)%64-(z//64)%64),c) for c,z in record["options"].items() if z>=4096]
    return min(taps)[1]

def manual_text(items,answers):
    selected=[]
    for kind in ("effect","object","goal"):
        subset=[p for p in items if p["kind"]==kind]
        used=set()
        for p in subset:
            s=render(p,answers[p["id"]])
            if s not in used:
                selected.append(s)
                used.add(s)
            if len(used)==2: break
    return " | ".join(selected)

def prompt(row,manual):
    return ("Solve this grid puzzle. U D L R are directions, S activates, Z undoes. Other letters click x,y at color c. "
            "Reply with one legal letter.\nRules from demos: "+(manual or "unavailable")+"\n"+row["obs"])

def prepare_group(name):
    frames,meta=cache_group(name)
    result=[]
    for i,(key,split,t,a,h,status,legal) in enumerate(meta):
        hist=[m[3] for m in meta[i-t:i]]
        row=build(key,frames[i-t:i+1],hist,legal)
        label=candidate(row,a)
        z=row["options"][label]
        gap=abs(a%64-z%64)+abs(a//64-z//64) if a>=4096 else 0
        same=gap==0 or frames[i,z//64%64,z%64]==frames[i,a//64%64,a%64]
        result.append(dict(key=key,split=split,t=t,action=a,label=label,dist=gap,same=bool(same),
            switch=bool(t>0 and hist[-1]!=a),last=status=="advance",**row))
    return result

def prepare():
    from world import LEVELS
    import multiprocessing as mp
    names=sorted(set(map(group,LEVELS)))
    with mp.get_context("fork").Pool(3) as pool:
        rows=sum(pool.map(prepare_group,names),[])
    for split in ("train","dev","test"):
        data=[r for r in rows if r["split"]==split]
        save(DS/f"actions_{split}.json",data)
        clicks=[r for r in data if r["action"]>=4096]
        print(split,len(data),"clicks",len(clicks),"exact",sum(r["dist"]==0 for r in clicks),
              "same within 3",sum(r["same"] and r["dist"]<=3 for r in clicks),flush=True)
if __name__=="__main__":
    prepare()
