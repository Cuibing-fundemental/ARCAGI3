"""Optional non-learning control using the same full history and candidate menu."""
import resource
import sys
from reach4_test import Repeat
from reach4_core import *


def main():
    actor=Repeat()
    out=HERE/"artifacts/reach4-study/repeat-ascending"
    first=out/"prefixes.json.gz"
    prefix,idx=reference(keys("test"))
    dump(first,prefix)
    bases=blank_bases(prefix)
    jobs=schedule(bases)
    previous=None
    for i,chunk in enumerate(jobs,1):
        target=out/"parts"/("%03d.json.gz"%i)
        if not target.is_file():
            data=compute_layer(actor,bases,idx,chunk,i,previous)
            dump(target,data)
        else:
            data=load(target)
            restore_layer(bases,chunk,data,i)
        previous=data
        print("Window",i,"eligible",len(chunk),"wins",sum(d[0]=="advance" for d in data["results"].values()),
              "peakMiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,
              "loaded",sum(n.startswith("generated_") for n in sys.modules),flush=True)
    result=assemble(out)
    print("Baseline",[(n,r["mean"],r["full"]) for n,r in result["summary"].items()])
    save(HERE/"reach4-study/checked/repeat.json",result)


if __name__=="__main__":main()
