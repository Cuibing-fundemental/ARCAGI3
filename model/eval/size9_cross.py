"""Frozen cross-over: both rule writers, both action models, identical observations."""
import argparse
from pathlib import Path
import last_flip as four
import size9_flip as nine
from world import HERE, read_json, save
from size9_plan import sha, WINDOWS

SIZES={"4B":four,"9B":nine}
BASE=HERE/"runs/last-rule9/cross"


def make_cases():
    small,large=[m.build_cases(WINDOWS)["first"] for m in SIZES.values()]
    assert len(small)==len(large)==755
    result=[]
    for x,y in zip(small,large,strict=True):
        assert all(x[k]==y[k] for k in ("key","k","start","turn","options","penalty"))
        assert x["prompts"]["blank"]==y["prompts"]["blank"]
        assert all(v==0 for v in x["penalty"])
        item={k:x[k] for k in ("key","k","start","turn","options","penalty")}
        texts={"blank":x["prompts"]["blank"]}
        actual={}
        for size,r in zip(SIZES,(x,y)):
            actual[size]=r["observed"]["bonus"]
            texts[size]=r["prompts"]["bonus"]
            if "opposite" in r["prompts"]:
                texts[size+"_flip"]=r["prompts"]["opposite"]
        item.update(prompts=texts,observed=actual)
        result.append(item)
    return {"first":result}


def meta(size,cases):
    driver=SIZES[size]
    return dict(size=size,actor="bonus",inputs=four.stamp(cases),
                script=sha(Path(__file__)),driver=sha(Path(driver.__file__)),
                weights=sha(driver.adapter("bonus")/"adapter_model.safetensors"))


def main():
    from network import config
    import torch
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and torch.cuda.device_count()==1
    args=config(argparse.ArgumentParser()).parse_args()
    assert args.precision=="bf16"
    four.check_inputs()
    nine.check_inputs()
    cases=make_cases()
    for size,driver in SIZES.items():
        args.size=size
        info=meta(size,cases)
        out=BASE/(size+".json")
        if out.exists():
            assert read_json(out)["meta"]==info
            continue
        scores=driver.evaluate("bonus",args,cases)
        assert len(scores["first"])==755
        save(out,dict(meta=info,logits=scores["first"]))
    print("Cross-over complete",four.stamp(cases),flush=True)


if __name__=="__main__":
    main()
