"""Compare length on the exact frozen states; never print prompts or generated text."""
import hashlib
import importlib.util
from collections import Counter
import json
import numpy as np
import re
import statistics
from common9 import HOME, OUT, sha, save, read_json
from teacher9 import cached, classify, fingerprint
from freeze9 import selection

def series(vals):
    vals=sorted(vals)
    return dict(n=len(vals),total=int(sum(vals)),mean=statistics.mean(vals),
                p10=vals[int((len(vals)-1)*.1)],median=statistics.median(vals),
                p90=vals[int((len(vals)-1)*.9)],maximum=max(vals),minimum=min(vals))

def describe(xs):
    result={k:series([x[k] for x in xs]) for k in
            ["prompt","output","reasoning","other","old","chars","text_bytes","raw_bytes","uncertainty","reconsider","duplicate_pct"]}
    result["short_truncated"]=sum(x["prior_truncated"] for x in xs)
    result["natural_end"]=sum(x["natural"] for x in xs)
    result["over_20k"]=sum(x["output"]>20000 for x in xs)
    result["accepted"]=sum(x["accepted"] for x in xs)
    result["prompt_output_correlation"]=float(np.corrcoef([x["prompt"] for x in xs],[x["output"] for x in xs])[0,1])
    result["mostly_distinct"]=sum(x["duplicate_pct"]<50 for x in xs)
    result["hedge_present"]=sum(x["uncertainty"]>0 for x in xs)
    result["reconsider_present"]=sum(x["reconsider"]>0 for x in xs)
    return result

def main():
    spec=importlib.util.spec_from_file_location("previous",HOME.parent/"distill9/teacher9.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows={(d["key"],d["t"]):d for d in read_json(OUT/"suffix.json")}
    data=[]
    for ident,entry in selection().items():
        row=rows[ident]
        d=cached(row)
        prev=old.cached(row)
        assert prev["limit"]==1536 and d["raw_id"]==entry["raw_id"]
        name=d["raw_id"]
        path=OUT/"raw"/(name+".response.sse")
        if path.exists():
            with path.open("rb") as f:
                f.seek(max(0,path.stat().st_size-4000))
                parts=[json.loads(l[6:]) for l in f.read().splitlines() if l.startswith(b"data: {")]
                usage=next(t["usage"] for t in reversed(parts) if t.get("usage"))
        else:
            path=OUT/"raw"/(name+".response.json")
            usage=read_json(path)["usage"]
        out=usage["completion_tokens"]
        reported=usage["completion_tokens_details"]["reasoning_tokens"]
        assert out==d["completion_tokens"] and d["finish"]=="stop"
        words=re.findall(r"[a-z]+|\d+",d["reasoning"].lower())
        spans=len(words)-7
        distinct=len(set(zip(*(words[i:] for i in range(8))))) if spans>0 else 0
        pct=round(100*(1-distinct/spans),3) if spans>0 else 0.
        text=d["reasoning"].lower()
        uncertainty=len(re.findall(r"\b(?:maybe|perhaps|possibly|alternatively|what if)\b",text))
        reconsider=len(re.findall(r"\b(?:wait|rethink|reconsider|on second thought|let me check|let me verify)\b",text))
        data.append(dict(prompt=d["prompt_tokens"],output=out,reasoning=reported,other=out-reported,
                         old=prev["completion_tokens"],prior_truncated=prev["finish"]!="stop",natural=d["finish"]=="stop",
                         chars=len(d["reasoning"]),text_bytes=len((d["reasoning"]+d["answer"]).encode()),
                         raw_bytes=path.stat().st_size,accepted=classify(row,d)=="accepted",
                         uncertainty=uncertainty,reconsider=reconsider,duplicate_pct=pct,key=ident[0],t=ident[1]))
    results=dict(all=describe(data),accepted=describe([x for x in data if x["accepted"]]),bins=[])
    for lo,hi in [(0,5000),(5000,10000),(10000,20000),(20000,30000),(30000,40000),(40000,50000),(50000,65537)]:
        a=[r for r in data if lo<=r["output"]<hi]
        results["bins"].append(dict(lower=lo,upper=hi,total=len(a),matched=sum(r["accepted"] for r in a)))
    assert results["all"]["output"]["total"]==12423313 and results["all"]["reasoning"]["total"]==12422389
    assert results["all"]["accepted"]==194 and results["all"]["natural_end"]==463
    results["rows"]=data
    save(OUT/"lengths.json",results)
    print("Length audit",[(k,round(v["mean"],3),v["median"]) for k,v in results["all"].items() if isinstance(v,dict)])
    print("Length counts",{k:v for k,v in results["all"].items() if not isinstance(v,dict)})
    print("Histogram",results["bins"])

if __name__=="__main__":
    main()
