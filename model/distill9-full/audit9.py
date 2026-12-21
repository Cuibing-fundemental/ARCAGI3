"""Link response inventory, training updates, validation choices and held-out trajectories."""
import math
from common9 import OUT, HOME, LEVELS, keys, check, read_json, save, sha, HASHES
from archive9 import digest
from verify9 import verify
from analyze9 import read_verified

OLD=HOME.parent/"distill9"/"runs"

def audit():
    check()
    index=read_json(OUT/"api-archive/index.json")
    assert index["sha256"]==digest(OUT/"api-archive"/index["archive"])
    assert index["verified_sha256"]==sha(OUT/"verified.json")
    teacher=read_json(OUT/"teacher_summary.json")
    eligible=read_json(OUT/"suffix.json")
    verified=read_json(OUT/"verified.json")
    labels={(t["key"],t["t"]):t for t in eligible}
    assert len(labels)==len(eligible)==2303 and index["counts"]["main"]==teacher["total"]==463
    assert teacher["accepted"]==194 and index["counts"]["main_reasoning_tokens"]==12422389
    assert teacher["accepted"]==len(verified)==index["counts"]["main_accepted"]
    assert teacher["teacher_source"]==sha(HOME/"teacher9.py")
    assert all(r["key"] in keys("train") and 1<=r["k"]<=20 for r in eligible)
    assert all(t["answer"] in labels[t["key"],t["t"]]["target"] and t["reasoning"].strip() for t in verified)
    path=OUT/"train"/"cot"
    proto=read_json(path/"protocol.json")
    selection=read_json(path/"selection.json")
    chosen=selection["chosen"]
    log=read_json(path/"log.json")
    old=read_json(OLD/"train/cot/protocol.json")
    same=("source","manifest","seed","plan","lr","batch","steps","epochs","rows","suffix","train","dev","selection")
    assert all(proto[k]==old[k] for k in same)
    assert proto["suffix"]==sha(OUT/"suffix.json")==sha(OLD/"suffix.json")
    assert proto["source"]=="76a91b3044200f246a6302c74f31b0bb25b7ffb0d4608d97fb1796a69f657de2"
    assert proto["scripts"]["train9.py"]==sha(HOME/"train9.py")
    assert proto["steps"]==len(log)==420
    assert proto["train"]==keys("train") and proto["dev"]==keys("dev")
    assert chosen==max(selection["candidates"],key=lambda r:(r["validation"],-r["epoch"]))
    assert chosen["sha"]==sha(path/"final"/"adapter_model.safetensors")
    assert log[-1]["lr"]==0.
    assert all(math.isfinite(e["norm"]) and e["norm"]>0 for e in log)
    assert all((e["aux"]>0)==(e["chains"]>0) for e in log)
    assert all(math.isfinite(e["direct"]+e["aux"]) and e["step"]==i for i,e in enumerate(log,1))
    assert proto["teacher"]==sha(OUT/"verified.json")
    assert proto["reasoning_tokens"]>0 and proto["reasoning_examples"]==len(verified)
    assert len(selection["candidates"])==2
    for c in selection["candidates"]:
        epoch=c["epoch"]
        ep=[e for e in log if e["epoch"]==epoch]
        assert len(ep)==210 and sum(e["chains"] for e in ep)==proto["reasoning_examples"]
        assert sum(e["reasoning_tokens"] for e in ep)==proto["reasoning_tokens"]
        dev=path/f"epoch{epoch}"/"dev"
        assert sha(dev.parent/"adapter_model.safetensors")==c["sha"]
        cfg=read_json(dev/"protocol.json")
        assert cfg["split"]=="dev" and cfg["adapter"]==c["sha"]
        verify(dev)
        result=read_verified(dev)
        assert c["validation"]==[result["mean"],result["wins"],result["full"]]
    previous=read_json(OLD/"train/cot/selection.json")["chosen"]["sha"]
    conditions={}
    for folder in sorted((OUT/"eval").glob("*/test")):
        if not (folder/"summary.json").exists():continue
        name=folder.parent.name
        adapter=previous if name.startswith("short-") else chosen["sha"]
        cfg=read_json(folder/"protocol.json")
        assert cfg["adapter"]==adapter and cfg["ids"]==keys("test") and cfg["dataset"]==HASHES
        measured=read_verified(folder)
        if "-think" in name:
            cap=int(name.split("-think")[1])
            assert cfg["cap"]==cap and cfg["temperature"]==0
            assert cfg["sources"]["generate9.py"]==sha(HOME/"generate9.py")
            if cap:
                trace=measured["driver"]
                assert trace["move_inputs"]==trace.get("closed",0)+trace.get("forced_close",0)
        conditions[name]=dict(adapter=adapter,mean=measured["mean"],summary=sha(folder/"summary.json"))
    for tag in ("short","cot"):
        roots=[OUT/"eval"/(tag+f"-think{lim}")/"test" for lim in (0,8192)]
        configs=[read_json(root/"protocol.json") for root in roots]
        assert all(root.parent.name in conditions for root in roots)
        assert {k:v for k,v in configs[0].items() if k!="cap"}=={k:v for k,v in configs[1].items() if k!="cap"}
    output=dict(epoch=chosen["epoch"],adapter=chosen["sha"],steps=len(log),dev=chosen["validation"][0],
                unchanged_fields=list(same),reasoning_tokens_per_epoch=proto["reasoning_tokens"],
                chains_per_epoch=proto["reasoning_examples"],updates_with_reasoning=sum(e["aux"]>0 for e in log),
                peak_gib=max(e["peak_gib"] for e in log),longest=proto["longest"],conditions=conditions,
                archive_sha=index["sha256"],total_generated=index["counts"]["completion_tokens"])
    save(OUT/"audit.json",output)
    print("Training verified",output["epoch"],output["adapter"],"conditions",sorted(conditions))

if __name__=="__main__":
    audit()
