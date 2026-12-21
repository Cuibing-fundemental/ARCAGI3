"""Create a separate BF16 snapshot for vLLM. Only materialize shards with a delta."""
import argparse
import os
from pathlib import Path
import json
import torch
from safetensors.torch import load_file,save_file
from common9 import OUT, initial, sha, save, read_json

def adapter(arm):
    return initial() if arm=="sft" else OUT/"train"/arm/"final"

def merged(arm):
    return OUT/"merged"/arm

def merge(arm):
    torch.set_num_threads(5)
    base=Path(os.environ["ARC_MODELS"])/"Qwen3.5-9B"
    source=adapter(arm)
    target=merged(arm)
    target.mkdir(parents=True,exist_ok=True)
    config=read_json(source/"adapter_config.json")
    assert config["r"]==16 and config["lora_alpha"]==32 and not config["use_dora"]
    scale=config["lora_alpha"]/config["r"]
    name=source/"adapter_model.safetensors"
    delta=load_file(name,device="cpu")
    assert len(delta)==132
    index=read_json(base/"model.safetensors.index.json")["weight_map"]
    expected={}
    for k in delta:
        if k.endswith(".lora_A.weight"):
            name_in_base=k.replace("base_model.model.model.layers.","model.language_model.layers.").replace(".lora_A.weight",".weight")
            expected[name_in_base]=(k,k.replace("lora_A","lora_B"))
    assert len(expected)==66 and set(expected)<=index.keys()
    meta=dict(base=str(base),adapter=sha(name),scale=scale,tensors=len(expected),source=sha(__file__))
    marker=target/"distill_provenance.json"
    if marker.exists():
        assert read_json(marker)==meta
        return
    changed={index[k] for k in expected}
    for path in sorted(base.iterdir()):
        if not path.is_file():continue
        dst=target/path.name
        if path.name not in changed:
            if not dst.exists():dst.symlink_to(path)
            assert dst.is_symlink() and dst.resolve()==path.resolve()
            continue
        assert not dst.is_symlink()
        weights=load_file(path,device="cpu")
        for key,(a,b) in expected.items():
            if index[key]!=path.name:continue
            ref=weights[key]
            grad=delta[b].float() @ delta[a].float()
            assert ref.shape==grad.shape and grad.isfinite().all() and grad.abs().max()>0
            weights[key]=(ref.float()+grad*scale).to(ref.dtype)
        tmp=dst.with_suffix(".part")
        save_file(weights,tmp,metadata={"format":"pt"})
        tmp.replace(dst)
        del weights
        print("Merged",path.name,flush=True)
    save(marker,meta)
    print("Ready",target,meta,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm")
    merge(parser.parse_args().arm)
