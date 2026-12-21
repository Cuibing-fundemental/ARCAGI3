"""Cross-check the transfer, matching, selection and gradient records."""
from collections import Counter
import gzip
import math
from common9 import OUT, keys, check, read_json, sha, save, HOME

def audit():
    check()
    index=read_json(OUT/"api-archive/index.json")
    assert index["sha256"]==sha(OUT/"api-archive"/index["archive"])
    teacher=read_json(OUT/"teacher_summary.json")
    eligible=read_json(OUT/"suffix.json")
    verified=read_json(OUT/"verified.json")
    labels={(t["key"],t["t"]):t for t in eligible}
    assert len(labels)==len(eligible)==index["counts"]["main"]==teacher["total"]==2303
    assert teacher["accepted"]==len(verified)==index["counts"]["main_accepted"]
    assert teacher["teacher_source"]==sha(HOME/"teacher9.py")
    assert all(r["key"] in keys("train") and 1<=r["k"]<=20 for r in eligible)
    assert all(t["answer"] in labels[t["key"],t["t"]]["target"] and t["reasoning"].strip() for t in verified)
    shared={}
    output={}
    for arm in ["actions","cot"]:
        path=OUT/"train"/arm
        proto=read_json(path/"protocol.json")
        selection=read_json(path/"selection.json")
        chosen=selection["chosen"]
        log=read_json(path/"log.json")
        common={k:v for k,v in proto.items() if k not in ("arm","teacher","reasoning_examples","reasoning_tokens")}
        if shared:
            assert common==shared
        shared=common
        assert proto["suffix"]==sha(OUT/"suffix.json")
        assert proto["scripts"]["train9.py"]==sha(HOME/"train9.py")
        assert proto["steps"]==len(log)==420
        assert proto["train"]==keys("train") and proto["dev"]==keys("dev")
        assert chosen==max(selection["candidates"],key=lambda r:(r["validation"],-r["epoch"]))
        assert chosen["sha"]==sha(path/"final"/"adapter_model.safetensors")
        assert log[-1]["lr"]==0.
        assert all(math.isfinite(e["norm"]) and e["norm"]>0 for e in log)
        assert all((e["aux"]>0)==(e["chains"]>0) for e in log)
        if arm=="cot":
            assert proto["teacher"]==sha(OUT/"verified.json")
            assert proto["reasoning_tokens"]>0 and proto["reasoning_examples"]==len(verified)
        else:
            assert not proto["teacher"] and not proto["reasoning_tokens"] and not proto["reasoning_examples"]
        for epoch in [1,2]:
            ep=[e for e in log if e["epoch"]==epoch]
            assert len(ep)==210 and sum(e["chains"] for e in ep)==proto["reasoning_examples"]
        for folder in (OUT/"eval").glob(arm+"*/test"):
            if (folder/"summary.json").is_file():
                assert read_json(folder/"protocol.json")["adapter"]==chosen["sha"]
        output[arm]=dict(epoch=chosen["epoch"],adapter=chosen["sha"],steps=len(log),dev=chosen["validation"][0],
                         reasoning_tokens_per_epoch=proto["reasoning_tokens"],
                         chains_per_epoch=proto["reasoning_examples"],updates_with_reasoning=sum(e["aux"]>0 for e in log),
                         peak_gib=max(e["peak_gib"] for e in log))
    save(OUT/"audit.json",output)
    print("Matched experiment verified",output)

if __name__=="__main__":
    audit()
