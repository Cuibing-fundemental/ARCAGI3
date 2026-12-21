import collections
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from safetensors import safe_open
from game_env import ROOT, LEVELS, Episode, read_json

out=ROOT/"results"
def readlines(name):
    return [json.loads(s) for s in (out/(name+".jsonl")).read_text().splitlines()]

def replay(row):
    game=Episode(row["key"])
    for code in row["actions"]:
        frame=game.engine.perform_action(game.engine.to_arc_action(code),raw=True)
        game.actions.append(code)
        game.receive(frame,"REPLAY")
    assert game.state==row["state"] and (game.state=="WIN")==bool(row["reward"])

def digest_adapter(checkpoint):
    h=hashlib.sha256()
    import torch
    with safe_open(out/checkpoint/"adapter_model.safetensors",framework="pt") as f:
        for name in parameter_order:
            key=name.replace(".default.weight",".weight")
            tensor=f.get_tensor(key)
            h.update(name.encode())
            h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

if __name__=="__main__":
    split=read_json(ROOT/"data/split.json")
    config=read_json(out/"config.json")
    complete=read_json(out/"completed.json")
    process=read_json(ROOT/"logs/process.json")
    assert process["returncode"]==0
    events=readlines("phases")
    expected_names=["model_load","base_eval","sft","sft_eval","grpo","grpo_eval"]
    assert [e["phase"] for e in events]==expected_names
    assert all(e["end"]<=n["start"] for e,n in zip(events,events[1:]))
    with (ROOT/"logs/gpu.csv").open() as f:
        measurements=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    for e in events:
        series=[r for r in measurements if e["start"]<=r["unix"]<=e["end"]]
        e["process_peak_mib"]=max((r["process_used_mib"] for r in series),default=None)
        e["device_peak_mib"]=max((r["device_used_mib"] for r in series),default=None)
    assert all(r["gpu"]==0 for r in measurements)
    summary={"hardware":read_json(out/"hardware.json"),"phases":events,"gpu_count":1,
        "wall_seconds":process["seconds"],"card_hours":process["seconds"]/3600,
        "process_peak_mib":max(r["process_used_mib"] for r in measurements),
        "allocator_peak_mib":max(e["allocated_mib"] for e in events),
        "reserved_peak_mib":max(e["reserved_mib"] for e in events),"eval":{}}
    sft=readlines("sft_epochs")
    assert len(sft)==config["sft_epochs"]
    summary["sft"]=sft
    for name in ("base_eval","sft_eval","grpo_eval"):
        rows=readlines(name)
        assert [r["key"] for r in rows]==split["test"] and len(rows)==14
        by_family={}
        for family in ("ar25","cd82"):
            sub=[r for r in rows if r["family"]==family]
            by_family[family]=dict(wins=sum(r["reward"] for r in sub),levels=len(sub),
                won_keys=[r["key"] for r in sub if r["reward"]])
        summary["eval"][name]=by_family
        for r in rows:
            assert 0<len(r["turns"])<=config["turn_limit"] and len(r["actions"])<=r["action_budget"]
            replay(r)
    rows=readlines("grpo_rollouts")
    updates=readlines("grpo_updates")
    assert len(rows)==64 and len(updates)==8
    step=0
    last=None
    for i,update in enumerate(updates):
        assert update["groups"]==[i*2,i*2+1]
        for gi in update["groups"]:
            group=rows[4*gi:4*gi+4]
            assert [r["index"] for r in group]==list(range(4))
            assert all(r["key"]==split["groups"][gi] and r["key"] in split["train"] and r["group"]==gi and r["policy_step"]==step for r in group)
            assert [r["reward"] for r in group]==update["rewards"][gi%2]
            assert abs(sum(r["advantage"] for r in group))<1e-5
            for r in group:
                replay(r)
                assert r["reward"] in (0,1) and len(r["actions"])<=r["action_budget"]
                assert all(len(t["old_logp"])==len(t["generated"])>0 for t in r["turns"])
        if last is not None: assert update["adapter_before"]==last
        last=update["adapter_after"]
        if update["nonzero"]: step+=1
        assert step==update["step"]
    assert complete["final_adapter_sha256"]==last
    parameter_order=read_json(out/"adapter_parameters.json")
    assert digest_adapter("sft_adapter")==updates[0]["adapter_before"]
    assert digest_adapter("grpo_adapter")==last
    grpo_seconds=next(e["seconds"] for e in events if e["phase"]=="grpo")
    summary["grpo"]=dict(trajectories=len(rows),groups=16,mixed_groups=sum(0<sum(rr)<4 for u in updates for rr in u["rewards"]),
        nonzero_updates=step,successful=sum(r["reward"] for r in rows),generated_tokens=sum(len(t["generated"]) for r in rows for t in r["turns"]),
        actions=sum(len(r["actions"]) for r in rows),turns=sum(len(r["turns"]) for r in rows),trajectories_per_hour=64*3600/grpo_seconds,
        family_rollouts={f:sum(r["family"]==f for r in rows) for f in ("ar25","cd82")})
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
