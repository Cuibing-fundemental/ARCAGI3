"""Train and evaluate the text backbone of Qwen3.5-4B on trajectory induction."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
import peft
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from formatting import prompt, LABELS

ROOT = Path(__file__).resolve().parent
BASE = os.environ.get("BASE_MODEL",str(ROOT.parent/"models/modelscope/Qwen3.5-4B"))


def read(name):
    path=ROOT/"data"/(name+".jsonl")
    print("Dataset",name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    return [json.loads(line) for line in path.read_text().splitlines()]


def text(r, mode="normal"):
    if "prompt" in r:
        return r["prompt"]
    rows=r["rows"]
    if mode=="empty":
        rows=[]
    elif mode=="swap":
        a,b=r["labels"]
        rows=[s.replace(a+":","@X@:").replace(b+":",a+":").replace("@X@:",b+":") for s in rows]
    return prompt(r["kind"],r["names"],r["labels"],rows)


def tokens(tok, content):
    s=tok.apply_chat_template([dict(role="user",content=content)],tokenize=False,
                              enable_thinking=False,add_generation_prompt=True)
    return tok.encode(s,add_special_tokens=False)


def example(tok,r):
    x=tokens(tok,text(r))
    y=tok.encode(r["answer"],add_special_tokens=False)+[tok.eos_token_id]
    return x,y,r["kind"]


def batchify(ids,pad):
    # Only right padding. Every readout is strictly before the padding.
    m=8*((max(map(len,ids))+7)//8)
    return torch.tensor([x+[pad]*(m-len(x)) for x in ids],device="cuda")


def backbone(model):
    return model.get_base_model() if isinstance(model,PeftModel) else model


def loss(model,tok,batch):
    inputs=batchify([x+y[:-1] for x,y,k in batch],tok.pad_token_id)
    net=backbone(model)
    hidden=net.model(input_ids=inputs,use_cache=False).last_hidden_state
    readouts,labels,weights=[],[],[]
    for i,(x,y,k) in enumerate(batch):
        readouts.append(hidden[i,len(x)-1:len(x)+len(y)-1])
        labels.extend(y)
        w=[1.]*len(y)
        if k in ("effect","object","goal"):
            w[:2]=[14.,14.]
        weights.extend(w)
    logits=net.lm_head(torch.cat(readouts))
    ce=F.cross_entropy(logits.float(),torch.tensor(labels,device="cuda"),reduction="none")
    w=torch.tensor(weights,device="cuda")
    return (ce*w).sum()/w.sum(),float(ce.detach().mean())


@torch.inference_mode()
def evaluate(model,tok,rows,mode,batch_size=12):
    model.eval()
    net=backbone(model)
    codes=[[tok.encode(s,add_special_tokens=False) for s in items] for items in (LABELS,[" higher"," lower"])]
    assert all(len(t)==1 for group in codes for t in group)
    channel,sign=[torch.tensor([v[0] for v in g],device="cuda") for g in codes]
    records=[]
    data=sorted([(tokens(tok,text(r,mode)),r) for r in rows],key=lambda pair:len(pair[0]))
    for start in range(0,len(rows),batch_size):
        chunk=data[start:start+batch_size]
        ids=[x for x,_ in chunk]
        idx=torch.arange(len(ids),device="cuda")
        def step(seqs,options):
            padded=batchify(seqs,tok.pad_token_id)
            last=torch.tensor([len(s)-1 for s in seqs],device="cuda")
            h=net.model(input_ids=padded,use_cache=False).last_hidden_state[idx,last]
            logits=net.lm_head(h).float()
            choice=logits[:,options]
            return choice.argmax(-1).tolist(),choice.tolist(),logits.argmax(-1).tolist()
        cols,pcol,free1=step(ids,channel)
        nxt=[seq+[codes[0][c][0]] for seq,c in zip(ids,cols)]
        dirs,pdir,free2=step(nxt,sign)
        for j,(_,r) in enumerate(chunk):
            c,d=cols[j],1-2*dirs[j]
            records.append(dict(id=r["id"],col=c,sign=d,channel_logits=pcol[j],direction_logits=pdir[j],
                                free_first=free1[j],free_second_given_col=free2[j],
                                compliant=free1[j]==codes[0][c][0] and free2[j]==codes[1][dirs[j]][0]))
    return records


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=1))
    tmp.replace(path)


def assess(net,tok,rows,path,mode="normal"):
    predictions=evaluate(net,tok,rows,mode)
    save(path,predictions)
    answers={r["id"]:r["answer"].splitlines()[0] for r in rows}
    acc=sum(LABELS[r["col"]]+(" higher" if r["sign"]==1 else " lower")==answers[r["id"]] for r in predictions)/len(rows)
    print("Evaluation",path,round(acc,4),"compliance",sum(r["compliant"] for r in predictions),len(rows),flush=True)
    return acc


def train(args,model,tok,out):
    raw=read(args.data)
    dev=read("dev")
    rng=random.Random(args.seed)
    data=[example(tok,r) for r in raw]
    data.sort(key=lambda r:len(r[0])+len(r[1]))
    print("Lengths",len(data),min(len(x)+len(y) for x,y,_ in data),max(len(x)+len(y) for x,y,_ in data),flush=True)
    if args.smoke:
        data=data[-args.batch*args.accum*3:]
        dev=dev[:12]
    if not args.adapter:
        cfg=LoraConfig(task_type="CAUSAL_LM",r=args.rank,lora_alpha=2*args.rank,lora_dropout=0.0,
                       target_modules=["q_proj","k_proj","v_proj","o_proj","in_proj_qkv","out_proj","gate_proj","up_proj","down_proj"])
        model=get_peft_model(model,cfg)
    model.print_trainable_parameters()
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.enable_input_require_grads()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)
    total=math.ceil(len(data)/(args.batch*args.accum))*args.epochs
    sched=transformers.get_cosine_schedule_with_warmup(opt,max(1,int(.05*total)),total)
    step=0
    start=time.monotonic()
    log=[]
    for epoch in range(args.epochs):
        buckets=[data[j:j+64] for j in range(0,len(data),64)]
        for b in buckets:
            rng.shuffle(b)
        batches=[b[j:j+args.batch] for b in buckets for j in range(0,len(b),args.batch)]
        rng.shuffle(batches)
        model.train()
        for j in range(0,len(batches),args.accum):
            group=batches[j:j+args.accum]
            opt.zero_grad(set_to_none=True)
            values=[]
            for batch in group:
                obj,ce=loss(model,tok,batch)
                (obj/len(group)).backward()
                values.append((float(obj.detach()),ce))
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            step+=1
            state=dict(epoch=epoch+1,step=step,total=total,loss=sum(v[0] for v in values)/len(values),
                       ce=sum(v[1] for v in values)/len(values),norm=float(norm),lr=sched.get_last_lr()[0],
                       seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            log.append(state)
            if step%10==0 or step<=3 or step==total:
                print(json.dumps(state),flush=True)
                save(out/"training.json",log)
        stage=out/f"epoch{epoch+1}"
        model.save_pretrained(stage)
        assess(model,tok,dev,stage/"dev.json")
    save(out/"training.json",log)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["train","eval","generate"])
    p.add_argument("--out",required=True)
    p.add_argument("--data",default="train")
    p.add_argument("--adapter")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--rank",type=int,default=16)
    p.add_argument("--lr",type=float,default=0.0001)
    p.add_argument("--seed",type=int,default=4711)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--checkpointing",action="store_true")
    p.add_argument("--modes",nargs="+",default=["normal","empty","swap"])
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--max-new",type=int,default=180)
    args=p.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=True)
    print("Runtime",torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name(),flush=True)
    save(out/(args.task+"-"+args.data+"-args.json"),dict(vars(args),base=BASE,torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__))
    tok=AutoTokenizer.from_pretrained(BASE)
    model=Qwen3_5ForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map={"":"cuda"},attn_implementation="sdpa")
    if args.adapter:
        model=PeftModel.from_pretrained(model,args.adapter,is_trainable=args.task=="train")
    if args.task=="train":
        train(args,model,tok,out)
    elif args.task=="eval":
        data=read(args.data)
        for mode in args.modes:
            assess(model,tok,data,out/f"{args.data}-{mode}.json",mode)
    else:
        data=read(args.data)
        model.eval()
        results=[]
        for r in data[:args.limit or None]:
            ids=tokens(tok,text(r))
            x=torch.tensor([ids],device="cuda")
            with torch.inference_mode():
                y=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=args.max_new,
                    do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id)
            generated=tok.decode(y[0,len(ids):],skip_special_tokens=True).strip()
            results.append(dict(id=r["id"],generated=generated,tokens=y.shape[1]-len(ids)))
            print(r["id"],generated,flush=True)
            save(out/f"{args.data}-generated.json",results)


if __name__=="__main__":
    main()
