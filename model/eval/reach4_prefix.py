"""Check a completed ascending partial range of the handoff test. Never extrapolate missing trials."""
import argparse
from multiprocessing import get_context
from collections import Counter
import reach4_verify as verifier
from reach4_verify import OUT,advance,check_action,images,branch
from reach4_core import *
from reach4_history import History
from reach4_metric import score
from world import Episode


def check_prefix(name):
    base=verifier.BASES[name]
    e=Episode(name)
    hist=History()
    counts=Counter()
    assert base["actions"]==LEVELS[name]["path"] and digest(e.grid)==base["frames"][0]
    for t,(action,model) in enumerate(zip(base["actions"],base["predictions"],strict=True)):
        if model is not None:check_action(e,hist,model,counts)
        assert advance(e,hist,counts,action)==base["frames"][t+1]
    assert e.status=="advance"
    return sum(x is not None for x in base["predictions"])


def check(stage,end,workers):
    path=ROOT/stage/"test"
    verifier.CONTROL=stage=="repeat"
    if verifier.CONTROL:path=HERE/"artifacts/reach4-study/repeat-ascending"
    if not verifier.CONTROL:
        cfg=read_json(path/"protocol.json")
        assert cfg["stage"]==stage and cfg["split"]=="test" and cfg["model"]=="Qwen3.5-4B"
        assert cfg["keys"]==keys("test") and cfg["order"]=="ascending" and cfg["scripts"]==proof()
        if stage!="base":assert cfg["weights"]==sha(weight(stage)/"adapter_model.safetensors")
    prefix=load(path/"prefixes.json.gz")
    assert set(prefix["images"])==set(h for b in prefix["bases"].values() for h in b["frames"])
    images(prefix["images"])
    bases=verifier.BASES=blank_bases(prefix)
    ids=keys("test")
    assert list(bases)==ids
    work=schedule(bases)
    assert 1<=end<=len(work)
    signatures={}
    for k,group in enumerate(work[:end],1):
        file=path/"parts"/f"{k:03}.json.gz"
        signatures[str(k)]=sha(file)
        restore_layer(bases,group,load(file),k)
    prior={}
    solved={name:[] for name in ids}
    sweeps=[]
    starts=0
    logical=0
    with get_context("fork").Pool(workers,maxtasksperchild=32) as pool:
        checked=sum(pool.imap_unordered(check_prefix,ids,chunksize=2))
        assert checked==sum(len(group) for group in work[:end])
        for k,group in enumerate(work[:end],1):
            data=load(path/"parts"/f"{k:03}.json.gz")
            starts+=len(group)
            nodes={r["key"]:r for r in data["trials"]}
            assert len(nodes)==len(data["trials"])
            assert list(nodes)==[n for n,t in group if bases[n]["actions"][t]!=bases[n]["predictions"][t][0]]
            images(data["images"])
            assert set(data["images"])==set(h for row in nodes.values() for h in row["frames"])
            checked+=sum(pool.imap_unordered(branch,list(nodes.values()),chunksize=2))
            wins=[]
            for name,t in group:
                if name in nodes:
                    node=nodes[name]
                    expected=[node["status"],len(node["events"]),t]
                elif k==1:expected=["advance",1,t+1]
                else:
                    status,n,index=prior[name]
                    expected=[status,n+1,index]
                assert data["results"][name]==expected
                logical+=expected[1]
                if expected[0]=="advance":
                    wins.append(name)
                    solved[name].append(k)
            prior=data["results"]
            score_now=sum(score(len(bases[n]["actions"]),max(v,default=0)) for n,v in solved.items())/len(ids)
            sweeps.append(dict(k=k,n=len(group),wins=len(wins),names=wins,
                          official=sum(LEVELS[n]["source"]=="official" for n in wins),
                          cumulative=score_now))
    levels=[level_summary(n,LEVELS[n]["source"],len(bases[n]["actions"]),solved[n],complete=False) for n in ids]
    summary=aggregate(levels)
    assert abs(summary["all"]["mean"]-score_now)<1.e-8
    for s,v in summary.items():del v["starts"]
    print("Verified lower bound",stage,"through",end,"starts",starts,"decisions",checked,
          "logical",logical,flush=True)
    print("Scores",[(src,round(s["mean"],4),s["positive"],s["full"]) for src,s in summary.items()],flush=True)
    print("Windows",[(s["k"],s["n"],s["wins"],s["official"]) for s in sweeps[:10]],flush=True)
    save(OUT/"partial"/(stage+"-through-"+str(end)+".json"),
         dict(stage=stage,through=end,starts=starts,decisions=checked,logical=logical,
              parts=signatures,reference=sha(path/"prefixes.json.gz"),windows=sweeps,records=levels,summary=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("repeat",*STAGES))
    p.add_argument("--through",type=int,default=10)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    check(a.stage,a.through,a.workers)
