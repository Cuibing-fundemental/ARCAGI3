"""Run evaluation using unlabeled prompts. Save every raw model decision."""
import argparse
import time
from runner import ROOT, BASE, read, save, tokens, text, evaluate, torch, AutoTokenizer, Qwen3_5ForCausalLM, PeftModel
from generate_batch import generate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--adapter")
    p.add_argument("--out",required=True)
    p.add_argument("--task",choices=["general","known","dev","both"],default="general")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--guide-limit",type=int,default=180)
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(BASE)
    net=Qwen3_5ForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map={"":"cuda"},attn_implementation="sdpa")
    if args.adapter:
        net=PeftModel.from_pretrained(net,args.adapter)
    net.eval()
    folder=ROOT/args.out
    start=time.monotonic()
    save(folder/f"settings-{args.task}.json",dict(vars(args),base=BASE,temperature=0))
    if args.task in ("general","both"):
        panels=read("blind")
        for mode in ["normal","empty","swap"]:
            preds=evaluate(net,tok,panels,mode)
            save(folder/f"test-{mode}.json",preds)
            print(mode,len(preds),round(time.monotonic()-start,2),flush=True)
    def free(name,dst,limit):
        data=read(name)
        results=[]
        for i in range(0,len(data),args.batch):
            chunk=data[i:i+args.batch]
            outputs=generate(net,tok,[text(r) for r in chunk],limit)
            results.extend(dict(id=r["id"],**o) for r,o in zip(chunk,outputs,strict=True))
            save(folder/(dst+"-generated.json"),results)
            print(name,len(results),len(data),round(time.monotonic()-start,2),flush=True)
    if args.task in ("general","both"):
        free("open","books-test",160)
        free("panel-examples","panel-examples",128)
    if args.task in ("known","both"):
        free("known-blind","known",args.guide_limit)
    if args.task=="dev":
        free("books-dev","books-dev",160)


if __name__=="__main__":
    main()
