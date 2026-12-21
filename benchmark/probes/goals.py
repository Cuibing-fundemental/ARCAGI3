"""Construct balanced held-out goal-transition probes with native counterfactuals."""
import random
from collections import defaultdict

import numpy as np
from build import (HERE, branch_step, color_stats, decode_click, describe, digest, encode_click,
                   read_json, run_step, save, snapshots)


def make_pair(source, eng, i, key, split, grid, t, action, prior, rng):
    def row(a, after, status):
        if a >= 4096:
            x,y = decode_click(a)
            cue = f"click color {int(grid[y,x])}"
        else:
            cue = f"button {a}"
        return dict(split=split,level=key,step=t,frame=digest(grid),action=a,cue=cue,status=status,
                    after=digest(after),recorded=a==action,values=describe(grid,after,status,color_stats(grid),a))
    after,status = branch_step(eng,action,source,i)
    assert status == "advance", (key,t,status)
    win = row(action,after,status)
    if split=="support":
        return [win,prior] if prior is not None else []
    legal = list(eng.get_actions() if source=="custom" else eng._available_actions)
    alts = [v for v in legal if v not in (0,6,action) and v<4096]
    if 6 in legal and source=="custom" and not eng.game_model.coordinate_clicks:
        alts.append(6)
    if action >= 4096 or 6 in legal:
        for color in np.unique(grid):
            ys,xs = np.where(grid==color)
            for _ in range(2):
                j = rng.randrange(len(xs))
                a = encode_click(int(xs[j]),int(ys[j]))
                if a in legal or (6 in legal and (source=="official" or eng.game_model.coordinate_clicks)):
                    alts.append(a)
    rng.shuffle(alts)
    def same_cue(a):
        if a>=4096 and action>=4096:
            x,y=decode_click(a)
            return win["cue"]==f"click color {int(grid[y,x])}"
        return False
    for alt in sorted(set(alts),key=lambda a:(not same_cue(a), alts.index(a))):
        if alt==action:
            continue
        after,st=branch_step(eng,alt,source,i)
        if st!="advance":
            return [win,row(alt,after,st)]
    if prior is not None:
        return [win,prior]
    return []


def make_goals(doc):
    source,game=doc["source"],doc["game"]
    rng=random.Random("goal-v1/" + source + "/" + game)
    # Only select levels unseen by the opposite split. Also exclude exact board
    # overlap with the pre-existing local-transition probes.
    forbidden = {s:{r["frame"] for rule in doc["rules"] for r in rule[s]} for s in ("support","test")}
    sampled = defaultdict(list)
    versions=set()
    for split,key,eng,grid,path,_ in snapshots(source,game):
        if len(sampled[split])>=2:
            continue
        if source=="custom" and split=="test":
            variant=key.split("-")[1]
            if variant in versions:
                continue
        initial=eng.level_index
        prior=None
        for t,a in enumerate(path):
            if t==len(path)-1:
                pair=make_pair(source,eng,initial,key,split,grid,t,a,prior,rng)
                opposite="support" if split=="test" else "test"
                if pair and not any(r["frame"] in forbidden[opposite] for r in pair):
                    sampled[split].append(pair)
                    forbidden[split].update(r["frame"] for r in pair)
                    if split=="test" and source=="custom":
                        versions.add(key.split("-")[1])
                break
            before=grid
            grid,st=run_step(eng,a,source,initial)
            assert st=="running"
            if a>=4096:
                x,y=decode_click(a)
                cue=f"click color {int(before[y,x])}"
            else:
                cue=f"button {a}"
            prior=dict(split=split,level=key,step=t,frame=digest(before),action=a,cue=cue,status=st,
                       after=digest(grid),recorded=True,values=describe(before,grid,st,color_stats(before),a))
    if not sampled["support"] or not sampled["test"]:
        return None
    return dict(field="level advances",sign=1,**{s:sum(sampled[s],[]) for s in ("support","test")})


if __name__=="__main__":
    folder=HERE/"goals"
    folder.mkdir(exist_ok=True)
    for p in sorted((HERE/"data").glob("*.json")):
        target=folder/p.name
        if not target.exists() or not target.stat().st_size:
            rule=make_goals(read_json(p))
            save(target,rule)
            print(p.stem, len(rule["support"]) if rule else 0,len(rule["test"]) if rule else 0,flush=True)
