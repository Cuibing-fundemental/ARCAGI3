"""Diagnostics conditional on format validity. These subsets do not select models."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from score import aggregate,compare,read
from score_books import parse,assess_one,metrics
from prepare_inputs import rows

P=Path("results")


def main():
    panels=rows("test")
    raw={k:{r["id"]:r for r in read(P/k/"test-normal.json")} for k in ("base","general")}
    kept=[r for r in panels if all(p[r["id"]]["compliant"] for p in raw.values())]
    results={"common_prefix_n":len(kept)}
    for name,p in raw.items():
        results[name]=aggregate(kept,[p[r["id"]] for r in kept])
    results["changes"]=compare(results["general"],results["base"])
    manuals=rows("books-test")
    outputs={k:{r["id"]:r["generated"] for r in read(P/k/"books-test-generated.json")} for k in raw}
    shared=[]
    counts={name:Counter() for name in raw}
    for r in manuals:
        rid=r["id"]
        parsed={k:dict((ctrl,e) for ctrl,e,count in parse(gen[rid]) if e and ctrl in r["gold"]) for k,gen in outputs.items()}
        keys=set.intersection(*(set(x) for x in parsed.values()))
        for ctrl in keys:
            facts=r["facts"]
            pos=[v for c,v in facts if c==ctrl]
            neg=[v for c,v in facts if c!=ctrl]
            flags={}
            for k,clauses in parsed.items():
                ev=list(clauses[ctrl])
                a=sum(ev in info for info in pos)
                b=sum(ev in info for info in neg)
                flags[k]=int(3*a>=2*len(pos) and a*len(neg)>b*len(pos))
            shared.append(dict(id=rid,control=ctrl,**flags))
        for k,gen in outputs.items():
            counts[k].update(assess_one(r,gen[rid])[0])
    results["shared_assertions"]=dict(n=len(shared),**{k:sum(x[k] for x in shared) for k in raw})
    results["unparsed_excluded"]={}
    for name,counts_ in counts.items():
        counts_["claims"]-=counts_["malformed"]
        results["unparsed_excluded"][name]=dict(f1=metrics(counts_)["f1"],precision=metrics(counts_)["precision"])
    print(results["common_prefix_n"],results["changes"]["transfer"],results["shared_assertions"],results["unparsed_excluded"])
    (P/"diagnostics.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
