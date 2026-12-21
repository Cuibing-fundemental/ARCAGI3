"""Replay every auxiliary full rollout and verify its budget and membership."""
from world import HERE, LEVELS, read_json, save, keys
from verify import verify_task
import argparse, hashlib, multiprocessing as mp

def main(root,options=False):
    for stage in ("base","sft","rl","suffix"):
        path=root/"checks"/stage
        if not path.is_dir(): continue
        file=path/"verified.json"
        results=read_json(file) if file.exists() else {}
        for p in sorted(path.glob("*.json")):
            if p.stem in {"verified","config","train-actions"}: continue
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            prior=results.get(p.name,{})
            if prior.get("sha256")==h and (not options or prior.get("candidates")): continue
            rows=read_json(p)
            assert sorted(r["key"] for r in rows)==sorted(keys("test"))
            assert all(not r["tail"] and not r["prefix"] for r in rows)
            with mp.get_context("fork").Pool(5,maxtasksperchild=12) as pool:
                out=pool.map(verify_task,[(r,options) for r in rows],chunksize=2)
            results[p.name]=dict(n=len(rows),steps=sum(n for n,w in out),wins=sum(w for n,w in out),sha256=h,candidates=options)
            print(stage,p.name,"verified",results[p.name],flush=True)
            save(file,results)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+")
    p.add_argument("--options",action="store_true")
    args=p.parse_args()
    for root in args.paths:
        main(HERE/root,args.options)
