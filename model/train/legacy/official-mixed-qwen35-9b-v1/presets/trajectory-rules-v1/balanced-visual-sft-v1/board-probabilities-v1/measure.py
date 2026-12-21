"""Board-paired probability probes for the frozen balanced policy."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
sys.path.insert(0, str(RUN))
from balanced_data import OLD, PRESET, read, records, digest, write
from mixed_env import NAMES, native_code
from policy import load, torch, PeftModel
from two_stage import ACT_SYSTEM, actor_text, chat, get_grammar, response_logprob

REG = {v:k for k,v in NAMES.items()}

def header(legal, previous):
    acts = [] if previous is None else [native_code(previous)]
    return "Allowed: "+",".join(NAMES[k] for k in sorted(legal))+". Recent: "+str(acts)+". Tool feedback: "

def make_groups():
    info=read(RUN/"data-info.json");lock=read(RUN/"panel-lock.json")
    train=read(RUN/"matched.json");test={r["id"]:r for r in read(OLD/"test.json")}
    assert len(train)==870 and len(lock["subset"])==21 and len(test)==174
    assert digest(RUN/"matched.json")==info["data_sha"] and digest(OLD/"test.json")==lock["test_sha"]==info["test_sha"]
    notes={r["key"]:r["rule"] for r in records(PRESET/"data/rule_targets.jsonl")}
    groups=[]
    for g in train:
        s,r=g["switch"],g["repeat"]
        head,s_board=s["controlled"].split("\n",1)
        h2,r_board=r["controlled"].split("\n",1)
        legal=sorted(REG[k] for k in head.split(". Recent:",1)[0].removeprefix("Allowed: ").split(","))
        a,b=r["action"],s["action"]
        assert head==h2==header(legal,a) and s["prev"]==r["prev"]==a!=b
        groups.append(dict(split="train",key=g["key"],sid=str(s["step"]),rid=str(r["step"]),a=a,b=b,
                           legal=legal,boards=[r_board,s_board],board_sha=[r["board"],s["board"]]))
    for si,ri in lock["subset"]:
        s,r=test[si],test[ri]
        legal=sorted(s["second"]["legal"])
        assert legal==sorted(r["second"]["legal"]) and s["key"]==r["key"]
        a,b=s["a"],s["b"]
        assert a==r["a"]==r["b"] and a!=b
        groups.append(dict(split="held",key=s["key"],sid=si,rid=ri,a=a,b=b,legal=legal,
             boards=[v["second"]["obs"].split("\n",1)[1] for v in (r,s)],
             board_sha=[v["second"]["board"] for v in (r,s)]))
    assert not {g["key"] for g in groups if g["split"]=="train"} & {g["key"] for g in groups if g["split"]=="held"}
    for g in groups:
        assert g["boards"][0]!=g["boards"][1] and len(set(g["board_sha"]))==2
        assert all((6 if g[k]>=4096 else g[k]) in g["legal"] for k in ("a","b"))
    return groups,notes

def branches(seq,root):
    needed={}
    node=root
    for i,token in enumerate(seq):
        assert token in node
        if len(node)>1:
            needed[tuple(seq[:i])]=(list(node),token)
        node=node[token]
    assert not node
    return needed

@torch.inference_mode()
def score(tok,model,grammar,context,legal,a,b):
    paths=[grammar.enc[k]+[tok.eos_token_id] for k in (a,b)]
    root=grammar.trie(legal)
    fork=next(i for i,(x,y) in enumerate(zip(*paths)) if x!=y)
    common=tuple(paths[0][:fork])
    slots=[branches(p,root) for p in paths]
    all_prefixes={k:v[0] for slot in slots for k,v in slot.items()}
    probs={}
    # Each shared branch is scored once. Deterministic grammar tokens have probability one.
    for prefix in sorted(all_prefixes,key=len,reverse=True):
        if prefix in probs:continue
        seq=context+list(prefix)
        assert len(seq)<=6144
        missing=[p for p in all_prefixes if p not in probs and prefix[:len(p)]==p]
        lo=min(map(len,missing))
        ids=torch.tensor([seq],device="cuda")
        logits=model(ids,use_cache=False,logits_to_keep=len(prefix)-lo+1).logits[0]
        for p in missing:
            legal_tokens=all_prefixes[p]
            vals=logits[len(p)-lo,legal_tokens].double().log_softmax(-1).tolist()
            probs[p]=dict(zip(legal_tokens,vals))
    lp_a,lp_b=[sum(probs[p][token] for p,(_,token) in slot.items()) for slot in slots]
    p_a,p_b=math.exp(lp_a),math.exp(lp_b)
    assert 0<p_a+p_b<=1+1e-10
    first_gap=probs[common][paths[1][fork]]-probs[common][paths[0][fork]]
    return dict(p_repeat=p_a,p_alternative=p_b,other=max(0.,1-p_a-p_b),
                q_alternative=p_b/(p_a+p_b),log_odds=lp_b-lp_a,first_gap=first_gap)

@torch.inference_mode()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and "5090" in torch.cuda.get_device_name(0)
    groups,notes=make_groups()
    weights=RUN/"sft_balanced_adapter/adapter_model.safetensors"
    sha=digest(weights)
    assert sha==read(RUN/"training.json")["adapter_sha"]==read(RUN/"summary.json")["weights"]["balanced"]
    tok,model=load("base")
    model=PeftModel.from_pretrained(model,RUN/"sft_balanced_adapter",is_trainable=False).eval()
    model.requires_grad_(False)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    grammar=get_grammar(tok)
    out=[];checks=[]
    for j,g in enumerate(groups):
        ans={k:v for k,v in g.items() if k!="boards"}
        for mode,previous in (("last",g["a"]),("masked",None)):
            head=header(g["legal"],previous)
            ans[mode]={}
            for side,board in zip(("repeat_board","switch_board"),g["boards"]):
                obs=head+"\n"+board
                ctx=chat(tok,ACT_SYSTEM,actor_text(notes[g["key"]],obs))
                x=score(tok,model,grammar,ctx,g["legal"],g["a"],g["b"])
                ans[mode][side]=x
                pattern=tuple(k>=4096 for k in (g["a"],g["b"]))
                if mode=="last" and side=="repeat_board" and pattern not in [tuple(c["pattern"]) for c in checks]:
                    err=[]
                    for code,field in ((g["a"],"p_repeat"),(g["b"],"p_alternative")):
                        event=dict(context=ctx,generated=grammar.enc[code]+[tok.eos_token_id],legal=g["legal"])
                        ref=float(response_logprob(model,event,grammar).sum())
                        err.append(abs(ref-math.log(x[field])))
                    # Separately run the exact training objective's first divergent token.
                    s1,s2=[grammar.enc[k]+[tok.eos_token_id] for k in (g["b"],g["a"])]
                    i=next(i for i,(x1,x2) in enumerate(zip(s1,s2)) if x1!=x2)
                    ids=torch.tensor([ctx+s1[:i]],device="cuda")
                    logits=model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                    gap=float(logits[s1[i]]-logits[s2[i]])
                    checks.append(dict(pattern=pattern,full_reference_log_errors=err,
                                       gap_error=abs(gap-x["first_gap"])))
        out.append(ans)
        if (j+1)%50==0 or j+1==len(groups):print("Scored groups",j+1,"of",len(groups),flush=True)
    torch.cuda.synchronize()
    assert sha==digest(weights) and len(checks)==4
    write(OUT/"probabilities.json",out)
    write(OUT/"run.json",dict(device=torch.cuda.get_device_name(0),gpu_mask=os.environ["CUDA_VISIBLE_DEVICES"],
          seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,weight_sha=sha,
          matched_sha=digest(RUN/"matched.json"),panel_sha=digest(RUN/"panel-lock.json"),test_sha=digest(OLD/"test.json"),
          rule_sha=digest(PRESET/"data/rule_targets.jsonl"),implementation_checks=checks,groups=len(out)))
    print("Probabilities and integrity checks saved",flush=True)

if __name__=="__main__":main()

