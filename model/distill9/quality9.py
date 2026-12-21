"""Describe teacher coverage and selection effects without exposing generated text."""
from collections import Counter
import hashlib
import json
from statistics import mean,median
from teacher9 import OUT, cached, classify

def quality(rows):
    matches=[r for r,d,c in rows if c=="accepted"]
    tokens=[d["completion_tokens"] for r,d,c in rows if c=="accepted"]
    return dict(n=len(rows),levels=len({r["key"] for r,d,c in rows}),accepted=len(matches),
                accepted_levels=len({r["key"] for r in matches}),rate=len(matches)/len(rows) if rows else None,
                output_mean=mean(tokens) if tokens else None,output_median=median(tokens) if tokens else None,
                output_gt512=sum(n>512 for n in tokens),output_gt1024=sum(n>1024 for n in tokens),
                counts=dict(Counter(c for r,d,c in rows)))

def main():
    data=json.loads((OUT/"suffix.json").read_text())
    assert len(data)==2303
    collection=[]
    for row in data:
        d=cached(row)
        collection.append((row,d,classify(row,d)))
    results={"all":quality(collection)}
    for name,f in [("source",lambda r:r["source"]),("switch",lambda r:str(r["switch"])),
                   ("depth",lambda r:str(r["k"])),("family",lambda r:r["key"].split("-")[0])]:
        groups=sorted({f(r) for r in data})
        results[name]={g:quality([v for v in collection if f(v[0])==g]) for g in groups}
    results["digest"]=hashlib.sha256((OUT/"verified.json").read_bytes()).hexdigest()
    (OUT/"quality.json").write_text(json.dumps(results,indent=2))
    print("Main set",results["all"])
    print("Switch",results["switch"])

if __name__=="__main__":
    main()
