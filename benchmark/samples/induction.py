"""Structured rule induction with disjoint prompt and outcome computation."""
from world import DS, LEVELS, group, cache_group, save
from make_data import observations, collect, sample_pairs, encode
import random, collections, numpy as np, hashlib

LETTERS="ABCDEF"

def compact(name):
    return (name.replace("color ","c").replace(" to ","-").replace(" center L1 distance"," L1")
            .replace(" occupied "," span").replace(" coordinates","").replace(" mean "," "))

def alias(label):
    if label.startswith("key "): return "K"+label[-1]
    return label.replace("click color ","tap c").replace("click ","tap ")

def render(panel,choice):
    name=compact(panel["names"][choice//2])
    sign=">" if choice%2==0 else "<"
    a,b=map(alias,panel["labels"])
    attr={"effect":"delta ","object":"changed pixels ","goal":"pre-win "}[panel["kind"]]
    return f"{attr}{name}: {a}{sign}{b}"

def question(kind,names,labels,rows):
    task={"effect":"signed change (old>new means new minus old)",
          "object":"number of changed pixels of each color",
          "goal":"pre-action values before a winning vs a live move"}[kind]
    return (f"Summarize a grid game rule for {task}. For each column compare {labels[0]} to {labels[1]} in each pair. "
            "Choose the largest absolute number of wins minus losses. "
            "A/B = first column higher/lower, C/D = second higher/lower, E/F = third higher/lower. Reply with one letter.\n"
            +" | ".join(names)+"\n"+"\n".join(rows)+"\nRule:")

def arrays(frames,meta):
    data=observations(frames,meta)
    out={}
    for kind,table in data.items():
        v=np.stack(list(table.values())).astype(np.int32)
        good=v!=-999
        if kind=="effect":
            good=good & np.roll(good,-1,axis=1)
            v=np.roll(v,-1,axis=1)-v
        out[kind]=table,v,good
    return out

def subset(name,split):
    frames,meta=cache_group(name)
    mask=[i for i,m in enumerate(meta) if m[1]==split]
    if not mask: return None
    records=[meta[i][:1]+["support"]+meta[i][2:6] for i in mask]
    return frames[mask],records

def panels(name,split,quota,seed):
    result=[]
    pair=subset(name,split)
    if not pair: return []
    frames,meta=pair
    tasks=collect(frames,meta,True)
    stats=arrays(frames,meta)
    for kind,(table,values,good) in stats.items():
        rng=random.Random(f"{seed}/{name}/{kind}")
        goal=kind=="goal"
        pool=[k for k,d in tasks.items() if (k[0]=="Win")==goal and sum(min(len(a),len(b)) for a,b in d["support"])>=2]
        if not pool: continue
        seen=set()
        for _ in range(quota*60):
            if len(seen)>=quota: break
            key=rng.choice(pool)
            pairs=sample_pairs(tasks[key]["support"],rng,goal,True)
            if len(pairs)<2: continue
            rev=rng.random()<0.5
            labels=key
            if rev:
                pairs=[(j,i) for i,j in pairs]
                labels=key[::-1]
            i,j=np.array(pairs).T
            wins=np.sign(values[:,i]-values[:,j]).sum(1)
            ok=np.flatnonzero(good[:,i].all(1)&good[:,j].all(1))
            possible=[int(k) for k in ok if abs(wins[k])>=max(2,0.6*len(pairs))]
            if not possible: continue
            best=rng.choice(possible)
            others=[int(k) for k in ok if abs(wins[k])<abs(wins[best])]
            if len(others)<2: continue
            ids=[best]+rng.sample(others,2)
            rng.shuffle(ids)
            names=[list(table)[k] for k in ids]
            rows=encode(kind,names,table,pairs,False,labels,rng)
            prompt=question(kind,names,labels,rows)
            if prompt in seen: continue
            seen.add(prompt)
            y=2*ids.index(best)+int(wins[best]<0)
            result.append(dict(name=name,kind=kind,labels=list(labels),names=names,question=prompt,y=y,
                    margins=[int(wins[k]) for k in ids],examples=pairs))
    return result

def outcomes(name,split,manual):
    pair=subset(name,split)
    if not pair: return {}
    frames,meta=pair
    tasks=collect(frames,meta,True)
    feats=arrays(frames,meta)
    result={}
    for p in manual:
        labels=tuple(p["labels"])
        reverse=labels not in tasks
        key=labels[::-1] if reverse else labels
        if key not in tasks: continue
        kind=p["kind"]
        table,v,ok=feats[kind]
        if not all(n in table for n in p["names"]): continue
        rng=random.Random(f"transfer/{name}/{kind}/{key}")
        pairs=sample_pairs(tasks[key]["support"],rng,kind=="goal",False,True)
        if not pairs: continue
        i,j=np.array(pairs).T
        if reverse: i,j=j,i
        ids=[list(table).index(n) for n in p["names"]]
        effect=np.where(ok[:,i]&ok[:,j],np.sign(v[:,i]-v[:,j]),0)
        result[p["id"]]=dict(net=effect[ids].sum(1).tolist(),n=len(pairs),ties=(effect[ids]==0).sum(1).tolist())
    return result

def prepare():
    names=sorted(set(map(group,LEVELS)))
    training=[]
    manuals={}
    probes={}
    for name in names:
        train=panels(name,"train",26,"train1")
        blocked={p["question"] for p in train}
        new=[p for p in panels(name,"train",12,"manual1") if p["question"] not in blocked]
        for p in new:
            p["id"]=hashlib.sha256((name+p["question"]).encode()).hexdigest()[:16]
        manuals[name]=new
        training+=train
    save(DS/"rule_train.json",training)
    save(DS/"manuals.json",manuals)
    for split in ("dev","test"):
        transfer={}
        tests=[]
        for name in names:
            transfer.update(outcomes(name,split,manuals[name]))
            tests.extend(panels(name,split,10,"independent"))
        assert not set(p["question"] for p in training)&set(p["question"] for p in tests)
        save(DS/f"transfer_{split}.json",transfer)
        save(DS/f"rule_{split}.json",tests)
        print(split,"new questions",len(tests),"transfer",len(transfer))
    print("SFT rules",len(training),"manuals",sum(map(len,manuals.values())))
    print("Kinds",collections.Counter(p["kind"] for p in training))

if __name__=="__main__":
    prepare()
