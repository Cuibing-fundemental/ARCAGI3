"""Audit demonstration splits, observation separation, and per-level supervision counts."""
import csv
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from reach4_core import HERE,DS,LEVELS,keys,load,read_json,save,sha,ROOT,MANIFEST,ORIGINAL

OUT=HERE/"reach4-study"


def run():
    manifest=read_json(DS/"manifest.json")
    assert sha(DS/"manifest.json")==MANIFEST
    samples=load(ROOT/"training/tuned/examples.json.gz")
    source=read_json(DS/"labels_train.json")
    labels={(r["key"],r["t"]):r for r in source}
    assert len(labels)==len(source)==3602
    counts=defaultdict(Counter)
    positions=set()
    for r in samples:
        name,t,task=r["key"],r["t"],r["task"]
        assert LEVELS[name]["split"]=="train" and 0<=t<len(LEVELS[name]["path"])
        assert task in ("rule","move") and (name,t,task) not in positions
        positions.add((name,t,task))
        c=counts[name]
        c[task]+=1
        if task=="move":
            assert labels[name,t]["same"]==r["target"]
            remain=len(LEVELS[name]["path"])-t
            c["equivalent"]+=int(len(r["target"])>1)
            c["last_five"]+=int(remain<=5)
            c["last_one"]+=int(remain==1)
    former=read_json(HERE/"runs/main4/selection.json")
    assert former["epoch"]==3 and sha(HERE/"runs/main4/epoch3/adapter_model.safetensors")==ORIGINAL
    summary=dict(original_adapter=ORIGINAL,epoch=former["epoch"],manifest=MANIFEST,groups={},intersection={})
    frames=defaultdict(set)
    rows=[]
    seen=set()
    for split in ("train","dev","test"):
        group=summary["groups"][split]={}
        names=keys(split)
        for key in names:
            assert key not in seen
            seen.add(key)
            info=LEVELS[key]
            assert info["split"]==split
            m=len(info["path"])
            frames[split].update(manifest[key]["frames"])
            assert len(manifest[key]["frames"])==m and manifest[key]["actions"]==info["path"]
            r=dict(key=key,source=info["source"],family=info["game"],split=split,m=m,
                   through_10=min(10,m),matched=int(m>=10))
            for field in ("rule","move","equivalent","last_five","last_one"):
                r[field]=counts[key][field]
            r["skipped"]=m-r["move"] if split=="train" else 0
            if split=="train":
                assert r["skipped"]==sum(not labels[key,t]["same"] for t in range(m))
            else:assert not r["move"] and not r["rule"]
            rows.append(r)
        for domain in ("all","official","custom"):
            sel=[r for r in rows if r["split"]==split and domain in ("all",r["source"])]
            record=dict(levels=len(sel),families=len(set(r["family"] for r in sel)))
            for field in ("m","through_10","matched","rule","move","skipped","equivalent","last_five","last_one"):
                record[field]=sum(r[field] for r in sel)
            group[domain]=record
        group["distinct_pre_action_frames"]=len(frames[split])
    assert len(seen)==453
    for a,b in combinations(frames,2):
        shared=frames[a]&frames[b]
        assert not shared
        summary["intersection"][a+"-"+b]=len(shared)
    dest=OUT/"lineage.csv"
    with dest.open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary["table_sha256"]=sha(dest)
    save(OUT/"checked/lineage.json",summary)
    print("Verified splits",len(rows),"levels",len(positions),"samples",summary["intersection"])
    for split,group in summary["groups"].items():print(split,group["all"])


if __name__=="__main__":run()
