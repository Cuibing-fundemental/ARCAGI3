"""Audit non-empty reasoning, closure and within-response repeated 8-token spans."""
from statistics import mean, median
from common9 import OUT, save, read_json, sha
from reach4_core import load

def scan(arm):
    root=OUT/"eval"/arm/"test"
    data=load(root/"generations.json.gz")
    meta=read_json(root/"protocol.json")
    assert sha(root/"summary.json")==read_json(root/"verified.json")["summary"]
    assert all(ids and len(ids)<=meta["cap"] for _,ids in data.values())
    counts={}
    for mode in (True,False):
        group=[ids for closed,ids in data.values() if mode==closed]
        if not group:continue
        fractions=[len(set(zip(*(seq[i:] for i in range(8)))))/(len(seq)-7) for seq in group if len(seq)>=8]
        counts["natural" if mode else "forced"]=dict(count=len(group),tokens=sum(map(len,group)),
            measured=len(fractions),median_unique_ratio=median(fractions),below_half=sum(r<.5 for r in fractions))
    return dict(total=len(data),mean_length=mean(len(ids) for _,ids in data.values()),
                median_length=median(len(ids) for _,ids in data.values()),**counts)

if __name__=="__main__":
    results={name:scan(name) for name in ["sft-think512","actions-think512","cot-think512","cot-think2048"]}
    save(OUT/"generation-audit.json",results)
    print("Generation audit",results)
