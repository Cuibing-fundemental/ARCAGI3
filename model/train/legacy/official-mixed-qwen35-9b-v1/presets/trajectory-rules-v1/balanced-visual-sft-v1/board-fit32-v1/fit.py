"""Paired SFT on exact legal-action probabilities in single-fork button grammars."""
import math
import os
import random
import sys
import time
from pathlib import Path
from inspect_pairs import D,R,read,write,digest
from balanced_data import PRESET,records
from policy import load,torch,PeftModel
from two_stage import ACT_SYSTEM,actor_text,chat,get_grammar
from torch.nn import functional as F

CAP=160
SEED=1210

def prompt_data(tok,g,note,arm,grammar):
    outputs=[]
    for side in ("repeat","switch"):
        r=g[side];legal=sorted(r["legal"])
        trie=grammar.trie(legal);pref=[]
        while len(trie)==1:
            t=next(iter(trie));pref.append(t);trie=trie[t]
        token=[]
        for k in legal:
            seq=grammar.enc[k]+[tok.eos_token_id]
            assert seq[:len(pref)]==pref
            fork=seq[len(pref)];token.append(fork);node=trie[fork]
            for t in seq[len(pref)+1:]:
                assert list(node)==[t];node=node[t]
            assert not node
        assert len(set(token))==len(legal)==len(trie)
        obs=r["obs"] if arm.removeprefix("single-")=="A" else r["obs"]+"\n"+r["delta"]
        ctx=chat(tok,ACT_SYSTEM,actor_text(note,obs))+pref
        assert len(ctx)<6144
        outputs.append(dict(ctx=torch.tensor([ctx],device="cuda"),tokens=torch.tensor(token,device="cuda"),
                            legal=legal,ia=legal.index(g["a"]),ib=legal.index(g["b"]),target=g["a" if side=="repeat" else "b"]))
    return outputs

def scores(model,r):
    return model(r["ctx"],use_cache=False,logits_to_keep=1).logits[0,-1].index_select(0,r["tokens"]).float()

def loss_for(model,r):
    logits=scores(model,r)
    idx=r["legal"].index(r["target"]);other=r["ib"] if idx==r["ia"] else r["ia"]
    # Exact two-candidate log loss. The full grammar ranking remains an independent metric.
    return F.softplus(logits[other]-logits[idx])

@torch.inference_mode()
def evaluate(model,cases):
    model.eval()
    raw=[]
    for group in cases:
        state=[]
        for r in group:
            logits=scores(model,r).double().cpu()
            ps=logits.softmax(0)
            state.append(dict(target=r["target"],chosen=r["legal"][int(logits.argmax())],legal=r["legal"],
                probs=ps.tolist(),qB=float(logits[[r["ia"],r["ib"]]].softmax(0)[1]),rank=1+int((logits>logits[r["legal"].index(r["target"])]).sum()),
                top_unique=bool((logits==logits.max()).sum()==1)))
        raw.append(state)
    metrics=dict(groups=len(raw),pair_both=sum(a["qB"]<.5<b["qB"] for a,b in raw),
            free_both=sum(all(v["target"]==v["chosen"] for v in group) for group in raw),
            free_states=sum(v["target"]==v["chosen"] for group in raw for v in group),
            mean_delta=sum(b["qB"]-a["qB"] for a,b in raw)/max(1,len(raw)),
            mean_pair_nll=-sum(math.log(max(1e-15,1-a["qB"]))+math.log(max(1e-15,b["qB"])) for a,b in raw)/max(1,2*len(raw)))
    return dict(metrics=metrics,raw=raw)

def go(arm):
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and "5090" in torch.cuda.get_device_name()
    panel=read(D/"panel.json");notes={r["key"]:r["rule"] for r in records(PRESET/"data/rule_targets.jsonl")}
    weights=R/"sft_balanced_adapter";sha=digest(weights/"adapter_model.safetensors")
    assert sha==read(R/"training.json")["adapter_sha"]
    tok,base=load("base")
    model=PeftModel.from_pretrained(base,weights,is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=[p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==11796480
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    grammar=get_grammar(tok)
    cases={s:[prompt_data(tok,g,notes[g["key"]],arm,grammar) for g in rows] for s,rows in panel.items()}
    if arm.startswith("single"):
        cases={"train":cases["train"][:1]}
    rng=random.Random(SEED);order=[]
    checks=[];updates=[];cap=30 if arm.startswith("single") else CAP
    def check(step):
        scored=evaluate(model,cases["train"])
        m=scored["metrics"];checks.append(dict(step=step,**m))
        write(D/(arm+"-curve.json"),checks)
        print(arm,step,m,flush=True)
        return scored
    scored=check(0)
    for step in range(1,cap+1):
        model.train();opt.zero_grad()
        ng=min(4,len(cases["train"]))
        if len(order)<ng:
            order=list(range(len(cases["train"])));rng.shuffle(order)
        batch=order[:ng];order=order[ng:]
        loss_sum=0.
        for i in batch:
            for r in cases["train"][i]:
                loss=loss_for(model,r)/(2*ng)
                loss.backward()
                loss_sum+=float(loss.detach())
        norm=float(torch.nn.utils.clip_grad_norm_(params,1))
        assert math.isfinite(loss_sum) and math.isfinite(norm) and norm>0
        opt.step();updates.append(dict(step=step,ids=batch,loss=loss_sum,norm=norm))
        if step%10==0 or (arm.startswith("single") and step==1):
            scored=check(step)
            if scored["metrics"]["pair_both"]>=(1 if arm.startswith("single") else 30):break
    final={"train":scored}
    for s,items in cases.items():
        if s!="train":final[s]=evaluate(model,items)
    dest=D/(arm+"-adapter")
    model.save_pretrained(dest)
    torch.cuda.synchronize()
    write(D/(arm+"-result.json"),dict(arm=arm,source_sha=sha,output_sha=digest(dest/"adapter_model.safetensors"),
        panel_sha=digest(D/"panel.json"),seed=SEED,cap=cap,threshold=30,rank=16,steps=updates,curve=checks,final=final,
        seconds=time.monotonic()-start,gpu_index=os.environ["CUDA_VISIBLE_DEVICES"],gpu=torch.cuda.get_device_name(),
        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("Saved",arm,flush=True)

if __name__=="__main__":
    arm=sys.argv[1];assert arm in ("A","B","single-A","single-B");go(arm)

