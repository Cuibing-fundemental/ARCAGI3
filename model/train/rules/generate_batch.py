"""Greedy free generation for anonymous trajectory prompts. Inputs only."""
import argparse
import time
import torch
from peft import PeftModel
from runner import ROOT,BASE,tokens,text,read,save,AutoTokenizer,Qwen3_5ForCausalLM


@torch.inference_mode()
def generate(model,tok,prompts,max_new):
    seqs=[tokens(tok,p) for p in prompts]
    m=max(map(len,seqs))
    ids=torch.tensor([[tok.pad_token_id]*(m-len(s))+s for s in seqs],device="cuda")
    mask=torch.tensor([[0]*(m-len(s))+[1]*len(s) for s in seqs],device="cuda")
    y=model.generate(ids,attention_mask=mask,max_new_tokens=max_new,do_sample=False,use_cache=True,
                     pad_token_id=tok.pad_token_id)
    out=[]
    for line in y[:,m:].tolist():
        complete=tok.eos_token_id in line
        if complete:
            line=line[:line.index(tok.eos_token_id)]
        out.append(dict(generated=tok.decode(line,skip_special_tokens=True).strip(),tokens=len(line),complete=complete))
    return out


def run():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--adapter")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--max-new",type=int,default=160)
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(BASE)
    model=Qwen3_5ForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map={"":"cuda"},attn_implementation="sdpa")
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter)
    model.eval()
    out=ROOT/args.out
    save(out/(args.data+"-generation-config.json"),dict(vars(args),base=BASE))
    data=read(args.data)[:args.limit]
    results=[]
    start=time.monotonic()
    for i in range(0,len(data),args.batch):
        rows=data[i:i+args.batch]
        decoded=generate(model,tok,[text(r) for r in rows],args.max_new)
        results.extend(dict(id=r["id"],**item) for r,item in zip(rows,decoded,strict=True))
        print(args.data,len(results),len(data),round(time.monotonic()-start,1),flush=True)
        save(out/(args.data+"-generated.json"),results)


if __name__=="__main__":
    run()
