"""Use the already completed 4B trials as an incomplete historical reference."""
from collections import defaultdict
from reach4_metric import level_summary,aggregate
from world import HERE,LEVELS,keys,read_json,save
from last_analysis import verified_rows
from last_plan import sha

OUT=HERE/"reach4-study"


def previous(role,modern):
    root=HERE/"runs"/("last-rule4" if modern else "main4")
    windows=[0,3,5,6,7,8,9,10] if modern else [0,1,3,5]
    won=defaultdict(set)
    seen=defaultdict(set)
    hashes={}
    for k in windows:
        fn=f"test-tail{k}.json" if k else "test-full.json"
        if modern:
            records,audit=verified_rows(role,k)
            hashes[k]=audit["hashes"]["sha256"]
        else:
            f=root/role/fn
            records=read_json(f)
            hashes[k]=sha(f)
        assert [r["key"] for r in records]==keys("test")
        for r in records:
            m=len(LEVELS[r["key"]]["path"])
            assert r["prefix"]==(max(0,m-k) if k else 0)
            if k>=m:continue
            budget=k or m
            seen[r["key"]].add(budget)
            if r["status"]=="advance" and len(r["steps"])<=budget:won[r["key"]].add(budget)
    rows=[level_summary(key,LEVELS[key]["source"],len(LEVELS[key]["path"]),won[key],False)
          for key in keys("test")]
    for r in rows:r["tested"]=sorted(seen[r["key"]])
    return dict(windows=windows,hashes=hashes,records=rows,summary=aggregate(rows))


def main():
    out={}
    for modern,roles in [(False,("base","sft","rl")),(True,("sft","terminal","bonus"))]:
        for role in roles:
            name=("sentence_" if modern else "manual_")+role
            data=previous(role,modern)
            out[name]=data
            print(name,sum(len(r["tested"]) for r in data["records"]),
                  [(s,round(d["mean"],4),d["positive"],d["full"]) for s,d in data["summary"].items()])
    save(OUT/"archive.json",out)


if __name__=="__main__":main()
