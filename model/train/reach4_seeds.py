"""Replicate the selected two-window 4B RL schedule with two disjoint action-sampling streams."""
import argparse
from pathlib import Path
import os
from reach4_core import HERE,SEED,read_json,save,sha,weight as original_weight
from reach4_learning import REPLICAS,TRAIN,curriculum


STREAMS={"seedb":SEED+10_000_000,"seedc":SEED+20_000_000}


def schedule():
    assert REPLICAS==6
    reference=read_json(TRAIN/"rl/log.json")
    assert len(reference)==224
    selected=read_json(TRAIN/"rl/selection.json")
    assert selected["tag"]=="through-2"
    assert sha(original_weight("rl")/"adapter_model.safetensors")==selected["sha256"]
    order=[(k,names) for k,names in curriculum() if k<=2]
    assert order==[(r["k"],r["names"]) for r in reference[:59]]
    assert len(order)==59 and sum(len(names) for _,names in order)==460
    return order


def path(stage):
    return TRAIN/stage/"final" if stage in STREAMS else original_weight(stage)


def definition(stage):
    plan=schedule()
    seeds={v+i*10000+100*j+r for v in (SEED,*STREAMS.values()) for i,(_,names) in enumerate(plan,1)
           for j in range(len(names)) for r in range(REPLICAS)}
    assert len(seeds)==3*2760
    return dict(arm=stage,script=sha(Path(__file__)),streams=STREAMS,sample_seed=STREAMS[stage],
                schedule_seed=SEED,train_through=2,batches=len(plan),validation_through=10,
                reference=sha(original_weight("rl")/"adapter_model.safetensors"),
                parent=sha(original_weight("tuned")/"adapter_model.safetensors"),
                method="Fixed two-window horizon; vary only sampling randomness; report every stream")


def train(stage):
    import torch
    from network import seed_all
    import reach4_train as fit
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
    info=definition(stage)
    dest=TRAIN/stage
    parent=original_weight("tuned")
    # This process runs one stream only. The schedule module retains its original order seed.
    assert fit.SEED==SEED and fit.curriculum is curriculum
    fit.SEED=STREAMS[stage]
    fit.curriculum=schedule
    seed_all(fit.SEED)
    fit.protocol(stage,dest,parent)
    spec=dest/"stream.json"
    if spec.is_file():assert read_json(spec)==info
    else:save(spec,info)
    base=read_json(TRAIN/"rl/protocol.json")
    assert read_json(dest/"protocol.json")==dict(base,stage=stage,seed=fit.SEED)
    if (dest/"selection.json").exists():
        assert sha(path(stage)/"adapter_model.safetensors")==read_json(dest/"selection.json")["sha256"]
        print("Already fitted",stage,flush=True)
        return
    start=parent
    if (dest/"resume.json").exists():
        state=read_json(dest/"resume.json")
        start=dest/state["folder"]
        assert sha(start/"adapter_model.safetensors")==state["sha"]
    model=fit.load_train(start)
    fit.rl(model,dest,False)
    selected=read_json(dest/"selection.json")
    assert len(selected["candidates"])==1 and selected["tag"]=="through-2"
    assert len(read_json(dest/"log.json"))==59
    assert sha(path(stage)/"adapter_model.safetensors")==selected["sha256"]
    print("Finished fixed-horizon training",stage,fit.SEED,flush=True)


def evaluate(stage):
    import reach4_eval
    import reach4_infer
    assert read_json(TRAIN/stage/"stream.json")==definition(stage)
    sel=read_json(TRAIN/stage/"selection.json")
    assert sha(path(stage)/"adapter_model.safetensors")==sel["sha256"] and sel["tag"]=="through-2"
    assert reach4_eval.weight is reach4_infer.weight is original_weight
    reach4_eval.weight=reach4_infer.weight=path
    reach4_eval.run(stage)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=tuple(STREAMS))
    p.add_argument("mode",choices=("preflight","train","full"))
    opt=p.parse_args()
    if opt.mode=="train":train(opt.stage)
    elif opt.mode=="full":evaluate(opt.stage)
    else:print("Fixed-horizon replication",definition(opt.stage))
