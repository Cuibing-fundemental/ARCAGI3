"""Re-evaluate fixed base and SFT policies on the three requested handoff windows."""
import argparse
import gc
import hashlib
import time
import torch
from world import HERE, DS, keys, save, read_json
from network import config, Policy, info
from play import evaluate

EXPECTED={
    "4":(3,"e54b32f800d67523b9f188dec3a24940703894e887718f61343fda41ea580da7"),
    "9":(2,"76a91b3044200f246a6302c74f31b0bb25b7ffb0d4608d97fb1796a69f657de2"),
}

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def test(n,phase):
    batch,inf=(4,16) if n=="4" else (2,10)
    origin=HERE/"runs"/("main"+n)
    args=config(argparse.ArgumentParser()).parse_args([
        "--size",n+"B","--precision","bf16","--inference",str(inf),
        "--batch",str(batch),"--seed","4711","--out",f"runs/windows357/main{n}/{phase}"])
    out=HERE/args.out
    selected,expected=EXPECTED[n]
    assert read_json(origin/"selection.json")["epoch"]==selected
    adapter=origin/f"epoch{selected}"
    assert digest(adapter/"adapter_model.safetensors")==expected
    ref=read_json(origin/phase/"manual.json")
    policy=Policy(args)
    if phase=="sft": policy.adapt(adapter,train=False)
    assert policy.compile(ref["answers"])==ref["text"]
    masks=ref["text"]
    before=time.time()
    scores={}
    for window in (3,5,7):
        result=evaluate(policy,masks,out,split="test",tail=window,seed=4711,temperature=0.)
        fn=f"test-tail{window}.json"
        new=read_json(out/fn)
        assert [r["key"] for r in new]==keys("test")
        rec={"counts":{k:r["wins"] for k,r in result.items()},"sha256":digest(out/fn)}
        if window in (3,5):
            old=read_json(origin/phase/fn)
            assert [r["key"] for r in old]==keys("test")
            rec.update(exact_records=sum(a==b for a,b in zip(old,new)),
                       same_outcomes=sum((a["status"]=="advance")== (b["status"]=="advance") for a,b in zip(old,new)))
        scores[str(window)]=rec
        print("Verified cohort",n,phase,window,rec,flush=True)
        save(out/"metadata.json",dict(args=vars(args),environment=info(),stage=phase,windows=scores,
                    adapter_sha256=expected if phase=="sft" else None,
                    rules_sha256=digest(origin/phase/"manual.json"),elapsed=time.time()-before))

def main():
    assert digest(DS/"manifest.json")=="948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3"
    assert torch.cuda.device_count()==1
    for n in ("4","9"):
        for phase in ("base","sft"):
            test(n,phase)
            gc.collect()
            torch.cuda.empty_cache()
    print("All handoff assessments complete",flush=True)

if __name__=="__main__":
    main()
