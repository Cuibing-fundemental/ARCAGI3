"""Audit non-empty reasoning, closure and within-response repeated 8-token spans."""
import argparse
from statistics import mean, median
from common9 import OUT, save, read_json, sha
from reach4_core import load

def scan(arm):
    root=OUT/"eval"/arm/"test"
    data=load(root/"generations.json.gz")
    meta=read_json(root/"protocol.json")
    assert sha(root/"summary.json")==read_json(root/"verified.json")["summary"]
    assert all(len(ids)<=meta["cap"] for _,ids in data.values())
    counts={}
    for mode in (True,False):
        group=[ids for closed,ids in data.values() if mode==closed]
        if not group:continue
        fractions=[len(set(zip(*(seq[i:] for i in range(8)))))/(len(seq)-7) for seq in group if len(seq)>=8]
        counts["natural" if mode else "forced"]=dict(count=len(group),tokens=sum(map(len,group)),
            measured=len(fractions),median_unique_ratio=median(fractions) if fractions else None,below_half=sum(r<.5 for r in fractions))
    lengths=sorted(len(ids) for _,ids in data.values())
    return dict(total=len(data),empty=lengths.count(0),max_length=max(lengths),p90_length=lengths[int(.9*len(lengths))],mean_length=mean(len(ids) for _,ids in data.values()),
                median_length=median(len(ids) for _,ids in data.values()),**counts)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arms",nargs="+")
    results={name:scan(name) for name in parser.parse_args().arms}
    save(OUT/"generation-audit.json",results)
    print("Generation audit",results)
