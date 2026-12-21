"""Match opposite expert decisions with identical previous action, rule and legal choices."""
import hashlib
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "switch-pairs-sft-v1"
sys.path.insert(0, str(OLD))
from prepare_pairs import PATHS, PRESET, read, records, write, start, move, prefix, delta, hx, observation, native_code

SPLIT = read(OLD / "split.json")
TEST = read(OLD / "test.json")
TEST_HASHES = {r[s]["board"] for r in TEST for s in ("first", "second")}
MAX_GROUPS = 12

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def test_alternative(key, row, alternative):
    path = PATHS[key]["actions"]
    t = row["step"]
    eng, grid, ix = prefix(key, t)
    assert hx(grid) == row["board"]
    end = "NOT_FINISHED"
    for count, code in enumerate([alternative] + path[t+1:], 1):
        if (6 if code >= 4096 else code) not in eng._available_actions:
            return ["UNAVAILABLE", count]
        _, end = move(eng, ix, code)
        if end != "NOT_FINISHED":
            break
    return [end, count]

def one_level(key):
    path = PATHS[key]["actions"]
    engine, grid, ix = start(key)
    feedback = ""
    pool = defaultdict(list)
    labels = defaultdict(set)
    previous_hash = None
    for t, action in enumerate(path):
        h = hx(grid)
        legal = tuple(sorted(engine._available_actions))
        if t:
            a = path[t-1]
            labels[(a,legal,h)].add(action)
            if h != previous_hash and not {h, previous_hash} & TEST_HASHES and (6 if a>=4096 else a) in legal:
                full = observation(grid, list(engine._available_actions), path[:t], feedback)
                controlled = observation(grid, list(legal), [a], "")
                pool[(a,legal)].append(dict(step=t,prev=a,action=action,board=h,obs=full,controlled=controlled))
        previous_hash = h
        before = grid.copy()
        grid, state = move(engine, ix, action)
        assert state == ("WIN" if t==len(path)-1 else "NOT_FINISHED")
        feedback = delta(before,grid) + " Status: " + state
    rng = random.Random("balanced/1209/"+key)
    candidates = []
    for (a,legal),rows in pool.items():
        kept = [r for r in rows if len(labels[(a,legal,r["board"])])==1]
        reps = [r for r in kept if r["action"]==a]
        for s in kept:
            if s["action"]==a:
                continue
            for r in reps:
                if r["board"]==s["board"]:
                    continue
                # Prefer similar recent trajectories, then nearby moments in this level.
                k = min(r["step"],s["step"],6)
                same_history = sum(path[r["step"]-j:r["step"]]==path[s["step"]-j:s["step"]] for j in range(1,k+1))
                candidates.append((-same_history,abs(r["step"]-s["step"]),rng.random(),s,r))
    taken=set()
    evaluated={}
    out=[]
    for _,_,_,s,r in sorted(candidates,key=lambda v:v[:3]):
        if len(out)>=MAX_GROUPS:
            break
        if s["board"] in taken or r["board"] in taken:
            continue
        for row, wrong in ((s,r["action"]),(r,s["action"])):
            cache=(row["step"],wrong)
            if cache not in evaluated:
                evaluated[cache]=test_alternative(key,row,wrong)
            if evaluated[cache][0]=="WIN":
                break
        else:
            assert s["prev"]==r["prev"]==r["action"] and s["action"]!=r["action"]
            assert s["controlled"].split("\n",1)[0]==r["controlled"].split("\n",1)[0]
            taken.update([s["board"],r["board"]])
            out.append(dict(key=key,switch=s,repeat=r,switch_wrong=evaluated[(s["step"],r["action"])],
                            repeat_wrong=evaluated[(r["step"],s["action"])]))
    return out

def main():
    assert digest(OLD/"test.json")==SPLIT["sha256"]["test.json"] and len(TEST)==174
    with ProcessPoolExecutor(max_workers=6) as pool:
        picked=[g for group in pool.map(one_level,SPLIT["train_levels"]) for g in group]
    keys={g["key"] for g in picked}
    assert picked and not keys & set(SPLIT["test_levels"])
    assert all(g[k]["board"] not in TEST_HASHES for g in picked for k in ("switch","repeat"))
    write(ROOT/"matched.json",picked)
    modes=Counter(("mouse" if g["repeat"]["action"]>=4096 else "button")+"->"+
                  ("mouse" if g["switch"]["action"]>=4096 else "button") for g in picked)
    info=dict(groups=len(picked),switch=len(picked),repeat=len(picked),matched_levels=len(keys),
              matched_families=len({k.split("-")[0] for k in keys}),train_levels=SPLIT["train_levels"],
              levels_without_matches=sorted(set(SPLIT["train_levels"])-keys),modes=dict(modes),
              test_sha=digest(OLD/"test.json"),data_sha=digest(ROOT/"matched.json"),
              reference_predictions={k:digest(OLD/(k+"-predictions.json")) for k in ("sft","pair")})
    write(ROOT/"data-info.json",info)
    print("Verified matches",len(picked),"levels",len(keys),"modes",dict(modes),flush=True)

if __name__=="__main__":
    main()

