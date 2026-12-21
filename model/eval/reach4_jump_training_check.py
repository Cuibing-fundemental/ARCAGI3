"""Verify new adaptive validation candidates and audit the original supplementary rewards."""
import argparse
from math import sqrt
from pathlib import Path
import numpy as np
from reach4_core import sha,save,load,read_json,proof,source_signature,keys
from reach4_learning import TRAIN
from reach4_jump import EXTRA,weight
from reach4_jump_train import setup
from reach4_jump_check import CHECKED,verify_raw
import reach4_check_train as original
from weights import read as tensors


def inspect(tag,workers):
    folder=TRAIN/tag
    source=weight("rl" if tag=="credit" else "tuned")/"adapter_model.safetensors"
    target=weight(tag)/"adapter_model.safetensors"
    settings=read_json(folder/"protocol.json")
    assert settings["start"]==sha(source) and settings["size"]=="4B"
    assert settings["scripts"]==proof()|source_signature(("reach4_learning","reach4_train"))
    assert settings["train"]==keys("train") and settings["development"]==keys("dev")
    assert read_json(folder/"jump.json")==setup(tag)
    selection=read_json(folder/"selection.json")
    table=selection["candidates"]
    assert [s["tag"] for s in table]==(["through-5","through-10"] if tag=="credit" else ["through-2"])
    reports={}
    for row in table:
        d=folder/row["tag"]
        trace=d/"validation.json.gz"
        dev=read_json(d/"development.json")
        assert dev["strategy"]=="1,+5,+1" and sha(trace)==dev["rollouts"]
        counts=verify_raw(load(trace),dev,"dev",workers)
        assert [dev["mean"],dev["wins"],dev["full"]]==row["validation"]
        reports[row["tag"]]=dict(counts=counts,summary=sha(d/"development.json"),trace=dev["rollouts"])
    best=max(range(len(table)),key=lambda i:(table[i]["validation"],-i))
    assert best==selection["choice"] and selection["tag"]==table[best]["tag"]
    assert selection["sha256"]==sha(target)==table[best]["sha256"]
    left,right=tensors(source),tensors(target)
    assert left.keys()==right.keys() and len(left)==132
    n=sum(v.size for v in left.values())
    assert n==10469376
    changed=sum(not np.array_equal(left[x],right[x]) for x in left)
    norm=sum(float(np.dot(v,v)) for v in left.values())
    amount=sum(float(np.dot(v-right[k],v-right[k])) for k,v in left.items())
    assert amount>0 and changed>0
    adapter=dict(trainable=n,changed=changed,arrays=len(left),delta=sqrt(amount/norm),selection=selection)
    def result(stage):
        assert stage==tag
        return adapter
    original.adapter=result
    if tag=="bonus":
        import reach4_check_bonus as mod
        mod.OUT=CHECKED.parent
        mod.inspect(workers)
    elif tag=="credit":
        import reach4_check_credit as mod
        mod.OUT=CHECKED.parent
        mod.confirm_adapter=lambda:result(tag)
        mod.inspect(workers)
    else:
        import reach4_check_seeds as mod
        mod.OUT=CHECKED.parent
        mod.inspect(tag,workers)
    save(CHECKED/f"{tag}-validation.json",dict(protocol=setup(tag),checks=reports,
        verifier=sha(Path(__file__)),reward_audit=sha(Path(mod.__file__)),selection=selection))
    print("Verified adaptive validation",tag,selection["tag"],table[best]["validation"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=EXTRA)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    inspect(args.tag,args.workers)
