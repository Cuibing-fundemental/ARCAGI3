"""Measure action shortcuts on reference states, never used as policy inputs."""
from world import DS, HERE, read_json, save
from perception import candidate, KEYS
from analyze import action_summary
import json

def baselines(split):
    rows=read_json(DS/f"actions_{split}.json")
    labels=read_json(DS/f"labels_{split}.json")
    tables={}
    for mode in ("nearest","repeat","first"):
        picks=[]
        last=None
        for r,lab in zip(rows,labels,strict=True):
            a=r["action"]
            opts=r["options"]
            prev=last if r["t"]>0 else None
            nearest=r["nearest"]
            if nearest<4096 and KEYS[nearest] in opts or nearest>=4096 and max(opts.values())>=4096:
                c=candidate(r,nearest)
            else:
                c=next(iter(opts))
            if mode=="repeat" and prev is not None and prev in opts.values():
                c=next(k for k,z in opts.items() if z==prev)
            if mode=="first": c=next(iter(opts))
            z=opts[c]
            picks.append(dict(key=r["key"],t=r["t"],correct=c in lab["same"],covered=bool(lab["same"]),exact=z==a,
                    click=a>=4096,clicked=z>=4096,switch=r["switch"],last=r["last"],options=opts))
            last=a
        tables[mode]=action_summary(picks)
    return tables

if __name__=="__main__":
    result={s:baselines(s) for s in ("dev","test")}
    save(HERE/"results/shortcuts.json",result)
    for split,rows in result.items():
        for k,r in rows.items(): print(split,k,*(round(r[x]*100,2) for x in ("accuracy","repeat","switch","pairs","click")))
