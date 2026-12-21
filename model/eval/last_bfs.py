"""Re-run the project's shortest-path solver on the exact native maps used in RL."""
from pathlib import Path
from collections import Counter
from multiprocessing import get_context
import runpy
from world import HERE, ROOT, LEVELS, DB, save, load_module, keys
from last_plan import certificate, verify_bfs, check_inputs

SETS = ROOT / "generators/visual-sets"
bfs = runpy.run_path(str(SETS / "verify_sets.py"))["bfs"]


def solve(k):
    r=LEVELS[k]
    g=r["game"]
    domain=load_module(DB/"custom"/g/"game.py").create_game()
    assert domain.search_actions_complete
    extra=SETS/g/"search.py"
    opt=load_module(extra) if extra.is_file() else None
    path,expanded=bfs(domain,r["level"],opt)
    orig=certificate(k)
    assert len(path)==orig["bfs_steps"]
    return k,dict(length=len(path),expanded=expanded,same_path=list(path)==r["path"],original=orig["expanded"])


if __name__=="__main__":
    check_inputs()
    train=verify_bfs()
    work=list(train)+[k for k in keys("test") if LEVELS[k]["source"]=="custom"]
    work.sort(key=lambda k:-certificate(k)["expanded"])
    results={}
    with get_context("fork").Pool(4,maxtasksperchild=8) as pool:
        for k,row in pool.imap_unordered(solve,work,chunksize=1):
            results[k]=row
            if len(results)%15==0: print("Verified",len(results),"/",len(work),flush=True)
    assert len(results)==180
    save(HERE/"last-study/bfs.json",results)
    for split in ("train","test"):
        part=[r for k,r in results.items() if LEVELS[k]["split"]==split]
        print("Solver verified",split,"levels",len(part),"same paths",sum(r["same_path"] for r in part),
              "total expanded",sum(r["expanded"] for r in part))
