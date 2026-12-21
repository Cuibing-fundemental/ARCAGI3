"""Locate a shared history where a different legal action would have finished a level."""
import json
from world import HERE, LEVELS, Episode, DS, read_json, save, group
from perception import action_text
import numpy as np

def cases(root):
    stages=[s for s in ("base","sft","rl") if (root/s/"test-actions.json").exists()]
    acts={s:{(r["key"],r["t"]):r for r in read_json(root/s/"test-actions.json")} for s in stages}
    final={s:{r["key"]:r for r in read_json(root/s/"test-full.json")} for s in stages}
    result=[]
    for key in sorted(final["sft"]):
        reference=LEVELS[key]["path"]
        i=len(reference)-1
        for stage in stages:
            episode=final[stage][key]
            path=[r[0] for r in episode["steps"]]
            if path[:i]!=reference[:i] or len(path)<=i: continue
            chosen=path[i]
            row=acts[stage][key,i]
            scores=np.array(list(row["options"].values()))
            probs=np.exp(scores-scores.max())
            probs/=probs.sum()
            e=Episode(key).prefix(i)
            e.play(reference[i])
            assert e.status=="advance"
            g=Episode(key).prefix(i)
            g.play(chosen)
            info=dict(key=key,stage=stage,common=i,needed=reference[i],actual=chosen,
                repeated=bool(i and reference[i-1]==chosen),actual_won=g.status=="advance",
                eventually=episode["status"]=="advance",top=episode["steps"][i][2],offline=row["picked"],
                probability=dict(zip(row["options"],probs.tolist())))
            result.append(info)
    save(root/"last-decision.json",result)
    for r in result:
        if r["common"]>0 and not r["eventually"] and r["repeated"]:
            print(root.name,r["key"],r["stage"],r["common"],action_text(r["needed"]),action_text(r["actual"]),
                  round(max(r["probability"].values()),3))
if __name__=="__main__":
    for root in sorted((HERE/"runs").iterdir()):
        if (root/"sft/test-actions.json").exists(): cases(root)
