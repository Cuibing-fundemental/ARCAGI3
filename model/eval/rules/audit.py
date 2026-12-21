"""Independent consistency checks from frame pixels and rendered examples."""
import collections
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from formatting import LABELS, KINDS, prompt
from make_data import HERE, OUT, SPLIT, load, cue


def audit():
    inventory=collections.Counter()
    frames_by_split=collections.defaultdict(set)
    signatures=collections.defaultdict(set)
    for path in sorted((HERE/"cache").glob("*.npz")):
        source,g=path.stem.split("-")
        frames,meta=load(path)
        assert all(hashlib.sha256(frame.tobytes()).hexdigest()==row[4] for frame,row in zip(frames,meta))
        inventory[source+"_steps"]+=len(frames)
        inventory[source+"_levels"]+=sum(r[-1]=="advance" for r in meta)
    for split in ("train","dev","test"):
        data=[json.loads(line) for line in (OUT/(split+".jsonl")).read_text().splitlines()]
        assert len(set(r["id"] for r in data))==len(data)
        for group in sorted(set((r["source"],r["game"]) for r in data)):
            source,g=group
            assert SPLIT[g]==split
            frames,meta=load(HERE/"cache"/f"{source}-{g}.npz")
            f=frames[:,4:-4,4:-4]
            @lru_cache(None)
            def value(idx, key):
                if " to " in key:
                    one,other=key.split(" center L1 distance")[0].split(" to ")
                    v=[value(idx,k+" mean "+axis) for axis in "xy" for k in (one,other)]
                    return None if None in v else abs(v[0]-v[1])+abs(v[2]-v[3])
                c=int(key.split()[1])
                if key==f"color {c}":
                    return int(np.count_nonzero((f[idx]==c)^(f[idx+1]==c)))
                y,x=np.where(f[idx]==c)
                if key.endswith(" area"):
                    return len(x)
                if "occupied" in key:
                    return len(set(x if " x " in key else y))
                arr=x if key.endswith(" x") else y
                return int(round(float((arr+4).mean()))) if len(arr) else None
            for r in data:
                if (r["source"],r["game"])!=group:
                    continue
                kind=r["kind"]
                assert kind in KINDS
                inventory[split+"_"+kind]+=1
                signatures[split].add(prompt(kind,r["names"],r["labels"],r["rows"]))
                seen=collections.defaultdict(set)
                for side in ("support","test"):
                    if not r[side]:
                        assert split=="train" and side=="test"
                        continue
                    results=[]
                    for t,pair in enumerate(r[side]):
                        scores=[]
                        decoded={}
                        for side_index,i in enumerate(pair):
                            level,partition,step,a,h,status=meta[i]
                            assert partition==side or split=="train"
                            assert level==meta[pair[0]][0]
                            assert status==("advance" if kind=="goal" and side_index==0 else "running")
                            if kind!="goal":
                                expected=r["cues"][side_index ^ int(r["reverse"])]
                                assert expected in dict(cue(a,frames[i])).values()
                            seen[side].add(h)
                            if kind!="goal":
                                seen[side].add(meta[i+1][4])
                            vals=[value(i,k) for k in r["names"]]
                            if kind=="effect":
                                after=[value(i+1,k) for k in r["names"]]
                                fields=[f"{a}>{b}" for a,b in zip(vals,after)]
                                vals=[b-a if b is not None else None for a,b in zip(vals,after)]
                            else:
                                fields=list(map(str,vals))
                            scores.append(vals)
                            decoded[r["labels"][side_index]]=" ".join(fields)
                        if side=="support":
                            assert dict(p.split(": ") for p in r["rows"][t].split(" | "))==decoded,(r['id'],r['names'],r['rows'][t],decoded)
                        results.append([0 if None in (a,b) else (a>b)-(a<b) for a,b in zip(*scores)])
                    if side=="support":
                        sums=list(map(sum,zip(*results)))
                        assert sums==r["margins"]
                        best=max(range(3),key=lambda c:abs(sums[c]))
                        assert sum(abs(s)==abs(sums[best]) for s in sums)==1
                        sign=1 if sums[best]>0 else -1
                        assert r["answer"].splitlines()[0]==LABELS[best]+(" higher" if sign==1 else " lower")
                        assert f"Supported in {sum(row[best]==sign for row in results)} of {len(results)} pairs." in r["answer"]
                    else:
                        assert results==list(map(list,zip(*r["outcomes"])))
                        inventory[split+"_pairs"]+=len(results)
                assert not seen["support"] & seen["test"]
                frames_by_split[split].update(seen["support"]|seen["test"])
    for one,two in (("train","test"),("train","dev"),("dev","test")):
        assert not signatures[one]&signatures[two]
        inventory[f"{one}_{two}_common_frames"]=len(frames_by_split[one]&frames_by_split[two])
    print(json.dumps(inventory,indent=2))
    (OUT/"audit.json").write_text(json.dumps(inventory,indent=2))


if __name__=="__main__":
    audit()
