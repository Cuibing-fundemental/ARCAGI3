"""Matched suffix SFT, optionally adding verified full teacher continuations."""
import argparse
import hashlib
import math
import random
import shutil
import time

from common9 import (OUT, DS, HOME, LEVELS, HASHES, SUFFIX, SEED, keys, check, sha, save, read_json,
                     initial, student, provenance, write_once)
from evaluate9 import evaluate
from reach4_metric import score
from reach4_history import LETTERS
from network import info
import torch
import torch.nn.functional as F
from functools import partial
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup

BATCH = 20
LR = 2.5e-5
EPOCHS = 2
TOKEN_CAP = 1728
SUFFIX_SHA = "cd5a1c6a86d067547bba1af6b17c2be375d1a151c3e6f991bd9cf5111ac80467"

def demonstration(p, row, teacher):
    tok = p.tok
    assert hashlib.sha256(row["text"].encode()).hexdigest() == teacher["prompt_sha"]
    assert teacher["answer"] in row["target"] and len(teacher["answer"])==1
    assert teacher["reasoning"].strip() and "<|" not in teacher["reasoning"]
    prompt = tok.apply_chat_template([dict(role="user",content=row["text"])],
        tokenize=False, enable_thinking=True, add_generation_prompt=True)
    assert prompt.endswith("<think>\n")
    encode = lambda s: tok.encode(s,add_special_tokens=False)
    x = encode(prompt)
    reasoning = encode(teacher["reasoning"]+"\n")
    closure = encode("</think>\n\n")
    answer = encode(teacher["answer"])
    assert len(answer)==1 and len(closure)==2 and len(reasoning)>1
    # Explicit boundaries match generation with a constrained final action.
    ids = x + reasoning + closure + answer + [tok.convert_tokens_to_ids("<|im_end|>")]
    assert len(ids) < p.net.config.max_position_embeddings and tok.decode(ids).endswith("</think>\n\n"+teacher["answer"]+"<|im_end|>")
    assert tok.decode(reasoning)==teacher["reasoning"]+"\n"
    return ids, len(x), len(reasoning)

def examples(p,pairs):
    assert sha(OUT/"suffix.json")==SUFFIX_SHA
    rows=read_json(OUT/"suffix.json")
    assert len(rows)==2303
    data=[]
    seen=set()
    for r in rows:
        k=r["k"]
        m=len(LEVELS[r["key"]]["path"])
        ident=r["key"],r["t"]
        assert LEVELS[r["key"]]["split"]=="train" and k==m-r["t"] and 0<k<=SUFFIX
        assert ident not in seen
        seen.add(ident)
        if r["rule_target"]:
            data.append((p.encode(r["rule_prompt"],r["rule_choices"]),r["rule_target"],.5,[0.]*26,None))
        cost=[0.]*26
        for letter,v in zip(r["choices"],r["penalty"],strict=True):
            cost[LETTERS.index(letter)]=v
        gain=(score(m,k)-score(m,k-1))/10
        w=1.+min(gain,2.)+int(k<=5)+int(k==1)+.5*int(r["switch"])
        thought=demonstration(p,r,pairs[ident]) if ident in pairs else None
        data.append((p.encode(r["text"],r["choices"]),r["target"],w,cost,thought))
    assert pairs.keys()<=seen
    return data

def micro(rows,length):
    pending=[]
    for row in sorted(rows,key=length,reverse=True):
        if pending and (len(pending)>=5 or (len(pending)+1)*length(pending[0])>TOKEN_CAP):
            yield pending
            pending=[]
        pending.append(row)
    if pending:yield pending

def split_mlp(forward, states,cutoff=4096,chunk=2048):
    # This operation has no inter-token dependency. Keep attention global.
    if states.shape[1]<=cutoff:
        return forward(states)
    def part(x):
        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(forward,x,use_reentrant=False,preserve_rng_state=False)
        return forward(x)
    return torch.cat([part(x) for x in states.split(chunk,dim=1)],dim=1)

def memory_mode(p, length):
    if not hasattr(p,"chunked"):
        for block in p.net.model.layers:
            block.mlp.forward=partial(split_mlp,block.mlp.forward)
        for block in p.net.model.layers[-12:]:
            attn=getattr(block,"self_attn",None) or block.linear_attn
            for name in ("q_proj","k_proj","v_proj","o_proj","in_proj_qkv","out_proj"):
                proj=getattr(attn,name,None)
                if proj is not None:
                    proj.forward=partial(split_mlp,proj.forward,cutoff=36000,chunk=4096)
        p.chunked=True
    # Recompute activations only in trainable decoder layers, for long sequences.
    for block in p.net.model.layers[-12:]:
        block._gradient_checkpointing_func=partial(checkpoint,use_reentrant=False,preserve_rng_state=False)
        block.gradient_checkpointing=length>2304

def direct_loss(p,batch):
    memory_mode(p,0)
    x,target,w,cost,_=zip(*batch)
    logits=p.logits(x)-torch.tensor(cost,device="cuda")
    valid=torch.tensor([[c in a for c in LETTERS] for a in target],dtype=torch.bool,device="cuda")
    nll=logits.logsumexp(-1)-logits.masked_fill(~valid,-1e8).logsumexp(-1)
    return (nll*torch.tensor(w,device="cuda")).sum()

def teacher_loss(p,batch,denominator):
    width=max(len(row[4][0]) for row in batch)
    memory_mode(p,width)
    ids=[]
    pos=[]
    targets=[]
    weights=[]
    for i,(_,_,w,_,(tokens,prefix,n)) in enumerate(batch):
        ids.append(tokens+[p.tok.pad_token_id]*(width-len(tokens)))
        pos.extend(range(i*width+prefix-1,i*width+len(tokens)-1))
        targets.extend(tokens[prefix:])
        # Total weight of the reasoning is independent of its length.
        weights.extend([.70*w/n]*n+[.06*w,.02*w,.20*w,.02*w])
    assert len(pos)==len(targets)==len(weights)
    with torch.autograd.graph.save_on_cpu(pin_memory=True) if width>20000 else nullcontext():
        h=p.net.model(input_ids=torch.tensor(ids,device="cuda"),use_cache=False).last_hidden_state
    selected=h.flatten(0,1)[torch.tensor(pos,device="cuda")]
    y=torch.tensor(targets,device="cuda")
    factors=torch.tensor(weights,device="cuda",dtype=torch.float32)/denominator
    # The head is frozen. Compute its exact vector-Jacobian product in chunks
    # so the full sequence, including its final move, stays in one decoder pass.
    total=torch.zeros((),device="cuda")
    gradient=torch.empty_like(selected)
    weight=p.net.lm_head.weight
    assert not weight.requires_grad
    for offset in range(0,len(targets),128):
        span=slice(offset,offset+128)
        z=selected[span].detach().requires_grad_()
        logits=F.linear(z,weight)
        value=(F.cross_entropy(logits.float(),y[span],reduction="none")*factors[span]).sum()
        gradient[span]=torch.autograd.grad(value,z)[0]
        total+=value.detach()
        del logits,value,z
    return total,selected,gradient

def teacher_step(p,batch,denominator):
    length=max(len(row[4][0]) for row in batch)
    if length<=44000:
        total,selected,gradient=teacher_loss(p,batch,denominator)
        selected.backward(gradient)
        return float(total)
    # Reclaim space after the frozen prefix has been used. No truncation or
    # attention reset, and no optimizer-owned tensors ever leave the device.
    frozen=[p.net.model.embed_tokens,*list(p.net.model.layers[:-12])]
    assert all(not parameter.requires_grad for module in frozen for parameter in module.parameters())
    assert p.net.lm_head.weight.data_ptr()!=p.net.model.embed_tokens.weight.data_ptr()
    hooks=[]
    def release(module,inputs,output):
        for layer in frozen:
            layer.cpu()
    def prefetch(module,inputs):
        module.cuda()
    def evict(module,inputs,output):
        module.cpu()
    if length>70000:
        for layer in frozen:
            layer.cpu()
            hooks.append(layer.register_forward_pre_hook(prefetch))
            hooks.append(layer.register_forward_hook(evict))
    else:
        hooks.append(frozen[-1].register_forward_hook(release))
    try:
        total,selected,gradient=teacher_loss(p,batch,denominator)
        p.net.lm_head.cpu()
        selected.backward(gradient)
        return float(total)
    finally:
        for hook in hooks:hook.remove()
        for layer in frozen+[p.net.lm_head]:
            layer.cuda()

def schedule(data):
    order=sorted(range(len(data)),key=lambda j:len(data[j][0][0]))
    rng=random.Random(SEED)
    for epoch in range(EPOCHS):
        bins=[order[i:i+80] for i in range(0,len(order),80)]
        for b in bins:rng.shuffle(b)
        groups=[b[i:i+BATCH] for b in bins for i in range(0,len(b),BATCH)]
        rng.shuffle(groups)
        assert sorted(sum(groups,[]))==list(range(len(data)))
        yield groups

import torch.distributed as dist

def rank_size():
    return (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)

def sync():
    if dist.is_initialized():dist.barrier()

def tasks(work,count):
    # Each microbatch appears exactly once. The optimizer still sees one
    # normalized loss over the same original group of 20 training items.
    jobs=[]
    for batch in micro(work,lambda r:len(r[0][0])):
        jobs.append((False,batch,len(batch)*len(batch[0][0][0])))
    for batch in micro([r for r in work if r[4]],lambda r:len(r[4][0])):
        width=len(batch[0][4][0])
        jobs.append((True,batch,len(batch)*width*(1.5+width/72000.)))
    costs=[0.]*count
    plan=[[] for _ in range(count)]
    for i in sorted(range(len(jobs)),key=lambda i:-jobs[i][2]):
        worker=min(range(count),key=costs.__getitem__)
        plan[worker].append(i)
        costs[worker]+=jobs[i][2]
    assert sorted(sum(plan,[]))==list(range(len(jobs)))
    return [[jobs[i][:2] for i in sorted(indices)] for indices in plan]

def gradients(p,work):
    rank,count=rank_size()
    total=sum(row[2] for row in work)
    direct=aux=0.
    chains=tokens=0
    p.model.zero_grad(set_to_none=True)
    for think,batch in tasks(work,count)[rank]:
        if think:
            aux+=teacher_step(p,batch,total)
            chains+=len(batch)
            tokens+=sum(r[4][2] for r in batch)
        else:
            val=direct_loss(p,batch)/total
            val.backward()
            direct+=float(val.detach())
    peak=torch.cuda.max_memory_allocated()/2**30
    if count>1:
        sums=torch.tensor([direct,aux,chains,tokens],dtype=torch.float64)
        dist.all_reduce(sums)
        direct,aux,chains,tokens=sums.tolist()
        peak_val=torch.tensor(peak)
        dist.all_reduce(peak_val,op=dist.ReduceOp.MAX)
        peak=peak_val.item()
        assert all(t.dtype==torch.float32 for t in p.params)
        flat=torch.cat([t.grad.flatten() if t.grad is not None else torch.zeros_like(t).flatten()
                        for t in p.params]).cpu()
        dist.all_reduce(flat,op=dist.ReduceOp.SUM)
        position=0
        for t in p.params:
            t.grad=flat[position:position+t.numel()].reshape(t.shape).to(t.device)
            position+=t.numel()
        assert position==flat.numel()
    assert chains==sum(r[4] is not None for r in work)
    assert tokens==sum(r[4][2] for r in work if r[4])
    return direct,aux,peak

def ensure_equal(p):
    if not dist.is_initialized():return
    digest=hashlib.sha256()
    for t in p.params:
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    all_hashes=[None]*dist.get_world_size()
    dist.all_gather_object(all_hashes,digest.hexdigest())
    assert len(set(all_hashes))==1

def snapshot(out,p,opt,sched,log,candidates):
    weights={k:v.detach().cpu() for k,v in p.model.named_parameters() if v.requires_grad}
    assert len(weights)==132
    state=dict(weights=weights,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
               log=log,candidates=candidates,protocol=sha(out/"protocol.json"),
               rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    tmp=out/"resume.tmp"
    torch.save(state,tmp)
    tmp.replace(out/"resume.pt")

def restore(out,p,opt,sched):
    path=out/"resume.pt"
    if not path.is_file():return [],[]
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["protocol"]==sha(out/"protocol.json")
    assert set(state["weights"])=={k for k,v in p.model.named_parameters() if v.requires_grad}
    with torch.no_grad():
        for name,param in p.model.named_parameters():
            if param.requires_grad:param.copy_(state["weights"][name])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    print("Restored",len(state["log"]),len(state["candidates"]),flush=True)
    return state["log"],state["candidates"]

def train(args):
    rank,count=rank_size()
    check()
    source=initial()
    label=args.arm
    out=OUT/"train"/label
    pairs={}
    if label=="cot":
        verified=read_json(OUT/"verified.json")
        pairs={(r["key"],r["t"]):r for r in verified}
        summary=read_json(OUT/"teacher_summary.json")
        assert len(pairs)==len(verified)==summary["accepted"] ==194 and summary["total"]==463
        assert summary["cutoff_sha256"]=="d7728bcce2c25f2d85a365c96b7d0ae278c47b1c635f77aaa5fc5e2272f08d3b"
        assert read_json(OUT/"cutoff.json")["verified_sha256"]==sha(OUT/"verified.json")
        assert summary["model"]=="deepseek-v4.1-flash" and summary["effort"]=="high"
    p=student(source,True)
    data=examples(p,pairs)
    plan=list(schedule(data))
    n=sum(map(len,plan))
    assert all(not v.requires_grad for v in p.net.lm_head.parameters())
    assert all("lora_" in k for k,v in p.model.named_parameters() if v.requires_grad)
    thought_sizes=[len(r[4][0]) for r in data if r[4]]
    if rank==0:print("Training rows",len(data),"reasoning rows",len(thought_sizes),"longest",max(thought_sizes,default=0),flush=True)
    meta=dict(model="Qwen3.5-9B",source=sha(source/"adapter_model.safetensors"),lr=LR,epochs=EPOCHS,
              arm=label,seed=SEED,steps=n,batch=BATCH,cap=TOKEN_CAP,rows=len(data),manifest=HASHES,
              plan=hashlib.sha256(str(plan).encode()).hexdigest(),suffix=sha(OUT/"suffix.json"),
              teacher=sha(OUT/"verified.json") if pairs else None,reasoning_examples=len(pairs),
              longest=max(thought_sizes,default=0),reasoning_tokens=sum(r[4][2] for r in data if r[4]),train=keys("train"),dev=keys("dev"),
              selection="max dev adaptive mean, wins, full, earliest",runtime=info(),
              scripts=provenance()|{"train9.py":sha(__file__),"prepare9.py":sha(HOME/"prepare9.py")})
    meta["gradient_aggregation"]="full-batch sum"
    if rank==0:
        write_once(out/"protocol.json",meta)
        print("Gradient workers",count,flush=True)
    sync()
    opt=torch.optim.AdamW(p.params,lr=LR,weight_decay=.01,fused=True)
    sched=get_cosine_schedule_with_warmup(opt,max(1,int(.07*n)),n)
    log,candidates=restore(out,p,opt,sched)
    ensure_equal(p)
    resume=len(log)
    step=0
    start=time.monotonic()-(log[-1]["seconds"] if log else 0.)
    for epoch,groups in enumerate(plan,1):
        folder=out/f"epoch{epoch}"
        if len(candidates)>=epoch:
            assert candidates[epoch-1]["sha"]==sha(folder/"adapter_model.safetensors")
            step+=len(groups)
            continue
        p.model.train()
        for ids in groups:
            step+=1
            if step<=resume:continue
            work=[data[j] for j in ids]
            thoughts=[row for row in work if row[4]]
            direct,aux,peak=gradients(p,work)
            norm=float(torch.nn.utils.clip_grad_norm_(p.params,1.,error_if_nonfinite=True))
            opt.step()
            sched.step()
            entry=dict(step=step,epoch=epoch,direct=direct,aux=aux,chains=len(thoughts),reasoning_tokens=sum(t[4][2] for t in thoughts),norm=norm,
                       lr=sched.get_last_lr()[0],seconds=round(time.monotonic()-start,2),
                       workers=count,peak_gib=round(peak,2))
            log.append(entry)
            if rank==0 and (step%5==0 or step<=2):
                snapshot(out,p,opt,sched,log,candidates)
                save(out/"log.json",log)
                print("Update",step,n,entry,flush=True)
        ensure_equal(p)
        if rank==0:
            save(out/"log.json",log)
            assert sum(e["chains"] for e in log if e["epoch"]==epoch)==len(pairs)
            assert sum(e["reasoning_tokens"] for e in log if e["epoch"]==epoch)==meta["reasoning_tokens"]
            p.model.save_pretrained(folder)
            memory_mode(p,0)
            p.model.eval()
            result=evaluate(p,folder,label+f"-epoch{epoch}","dev",folder/"dev")
            candidates.append(dict(epoch=epoch,sha=sha(folder/"adapter_model.safetensors"),
                                   validation=[result["mean"],result["wins"],result["full"]]))
            save(out/"candidates.json",candidates)
            snapshot(out,p,opt,sched,log,candidates)
        sync()
        if rank!=0:candidates=read_json(out/"candidates.json")
    if rank!=0:return
    assert step==len(log)==n
    chosen=max(candidates,key=lambda c:(c["validation"],-c["epoch"]))
    final=out/"final"
    final.mkdir(exist_ok=True)
    for name in ("adapter_model.safetensors","adapter_config.json"):
        shutil.copyfile(out/f"epoch{chosen['epoch']}"/name,final/name)
    assert sha(final/"adapter_model.safetensors")==chosen["sha"]
    save(out/"selection.json",dict(chosen=chosen,candidates=candidates))
    print("Selected",label,chosen,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("actions","cot"))
    train(parser.parse_args())
