"""Measure shorter budgets with the same engine context, weights and scoring as 8192."""
import argparse
from generate9 import Reasoner, run, check, OUT, sha, write_once, read_json, adapter

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("limits",nargs="+",type=int)
    opt=parser.parse_args()
    assert all(0<cap<8192 for cap in opt.limits)
    check()
    root=OUT/"eval"
    origin=root/(opt.arm+"-think0")/"test"/"protocol.json"
    cfg=read_json(origin)
    assert cfg["max_model_len"]==10240 and cfg["adapter"]==sha(adapter(opt.arm)/"adapter_model.safetensors")
    write_once(root/(opt.arm+"-budgets.json"),dict(caps=opt.limits,program=sha(__file__),
               reference=sha(origin),context=10240,adapter=cfg["adapter"]))
    driver=Reasoner(opt.arm,8192)
    from vllm import SamplingParams
    assert driver.context==cfg["max_model_len"]
    for cap in opt.limits:
        driver.limit=cap
        driver.reason=SamplingParams(temperature=0,max_tokens=cap,stop_token_ids=[driver.end],
                                     detokenize=False,skip_special_tokens=False)
        print("Inference budget",cap,driver.context,flush=True)
        run(driver,opt.arm,"test")
        result=read_json(root/(opt.arm+f"-think{cap}")/"test"/"protocol.json")
        assert result==cfg|dict(cap=cap)

if __name__=="__main__":
    main()
