"""Attribute the paired score gap to the first native decision and later handoffs."""
import math
from statistics import median
from collections import Counter
from common9 import OUT, LEVELS, DS, keys, read_json, save, sha, check
from reach4_core import load
from perception import action_text

def records(n,menu,labels):
    folder=OUT/"eval"/f"cot-think{n}"/"test"
    result=read_json(folder/"summary.json")
    assert read_json(folder/"verified.json")["summary"]==sha(folder/"summary.json")
    assert sha(folder/"rollouts.json.gz")==result["rollouts"]
    scores={d["key"]:d for d in result["records"]}
    gen=load(folder/"generations.json.gz") if n else {}
    out={}
    for t in load(folder/"rollouts.json.gz")["trials"]:
        if t["k"]!=1:continue
        key=t["key"]
        path=LEVELS[key]["path"]
        assert key not in out and len(t["events"])==1
        e=t["events"][0]
        actions=list(menu[key]["options"].items())
        chosen=[v for c,v in actions].index(e[0])
        assert len(actions)==len(e[5])
        legal=[math.exp(x-max(e[5])) for x in e[5]]
        label=labels[key,len(path)-1]["same"]
        success=t["status"]=="advance"
        assert success==(actions[chosen][0] in label)
        assert success==(scores[key]["k"]>0)
        closed,ids=gen[e[3]] if n else (None,[])
        out[key]=dict(win=success,score=scores[key]["points"],k=scores[key]["k"],
            action=action_text(e[0]),letter=actions[chosen][0],repeat=len(path)>1 and e[0]==path[-2],
            probability=legal[chosen]/sum(legal),changed_by_penalty=chosen!=max(range(len(legal)),key=legal.__getitem__),
            prompt=e[3],closed=closed,tokens=len(ids),token_digest=tuple(ids))
    assert list(out)==keys("test")
    return out

def compare(a,b):
    delta=sum(b[k]["score"]-a[k]["score"] for k in a)/len(a)
    loss=[k for k in a if a[k]["win"] and not b[k]["win"]]
    gain=[k for k in a if b[k]["win"] and not a[k]["win"]]
    same=[k for k in a if a[k]["prompt"]==b[k]["prompt"]]
    gate=sum(b[k]["score"]-a[k]["score"] for k in loss+gain)/len(a)
    return dict(delta=delta,first_gate=gate,later=delta-gate,
        lost=len(loss),gained=len(gain),same_input=len(same),
        lost_same=len(set(loss)&set(same)),gained_same=len(set(gain)&set(same)),
        lost_closed=sum(bool(b[k]["closed"]) for k in loss),
        lost_probability_over_90=sum(b[k]["probability"]>.9 for k in loss),
        changed_by_penalty=sum(b[k]["changed_by_penalty"] for k in a),
        lost_repeat_to_switch=sum(a[k]["repeat"] and not b[k]["repeat"] for k in loss))

def main():
    check()
    menu={r["key"]:r for r in read_json(DS/"actions_test.json") if r["last"]}
    labels={(r["key"],r["t"]):r for r in read_json(DS/"labels_test.json")}
    all_runs={n:records(n,menu,labels) for n in (0,512,2048)}
    def group(key):
        p=LEVELS[key]["path"]
        return "start" if len(p)==1 else "repeat" if p[-1]==p[-2] else "switch"
    summary={}
    for n,items in all_runs.items():
        row=compare(all_runs[0],items)
        row["median_top_probability"]=median(v["probability"] for v in items.values())
        row["by_reference"]={g:dict(n=sum(group(k)==g for k in items),
            won=sum(v["win"] for k,v in items.items() if group(k)==g),
            repeated=sum(v["repeat"] for k,v in items.items() if group(k)==g))
            for g in ("start","repeat","switch")}
        print(n,row)
        summary[n]=row
    left,right=all_runs[512],all_runs[2048]
    paired=[k for k,x in left.items() if x["closed"] and x["prompt"]==right[k]["prompt"]]
    sensitivity=dict(eligible=len(paired),trace_changes=sum(left[k]["token_digest"]!=right[k]["token_digest"] for k in paired),
                     action_changes=sum(left[k]["action"]!=right[k]["action"] for k in paired))
    print("Budget sensitivity",sensitivity)
    details=[]
    for k in keys("test"):
        observations={}
        for n,items in all_runs.items():
            observations[n]={s:v for s,v in items[k].items() if s!="token_digest"}
        details.append(dict(key=k,group=group(k),reference_tail=[action_text(v) for v in LEVELS[k]["path"][-7:]],
                            modes=observations))
    save(OUT/"decision-diagnosis.json",dict(summary=summary,budget_sensitivity=sensitivity,levels=details))

if __name__=="__main__":
    main()
