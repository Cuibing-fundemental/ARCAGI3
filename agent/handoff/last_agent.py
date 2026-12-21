"""Two sequential calls to one Qwen policy: a free-form rule followed by a legal action."""
import torch
import torch.nn.functional as F
import numpy as np
from transformers import GenerationConfig
from network import ABC
from world import LEVELS, keys, HERE, save, read_json
from last_history import action_prompt, snapshot, sha
from play import Game, summary
from last_reward import training_score
import time


class Agent:
    def __init__(self, policy, args):
        self.p = policy
        self.args = args
        self.tok = policy.tok
        self.tok.padding_side = "left"
        self.end_ids = sorted({self.tok.eos_token_id,self.tok.pad_token_id})
        self.cache = {}

    @torch.no_grad()
    def rules(self, questions, train):
        p,t = self.p,self.tok
        p.model.eval()
        texts = [p.start+q+p.end for q in questions]
        data = t(texts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        assert data.input_ids.size(1)<=1536
        cfg = GenerationConfig(max_new_tokens=self.args.rule_tokens,
              eos_token_id=self.end_ids,pad_token_id=t.pad_token_id,do_sample=train,use_cache=True,
              return_dict_in_generate=True,output_scores=train,
              **(dict(temperature=self.args.rule_temp,top_k=0,top_p=1.0,typical_p=1.0,repetition_penalty=1.0) if train else {}))
        generated = p.net.generate(**data,generation_config=cfg)
        produced = generated.sequences[:,data.input_ids.shape[1]:]
        if train:
            old = torch.stack([F.log_softmax(logits.float(),-1).gather(1,produced[:,j:j+1]).squeeze(1)
                                for j,logits in enumerate(generated.scores)],1).cpu().tolist()
        result=[]
        for j,seq in enumerate(produced.cpu().tolist()):
            length = next((i+1 for i,c in enumerate(seq) if c in self.end_ids),len(seq))
            ids = seq[:length]
            rule = t.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
            result.append((rule,ids,old[j][:length] if train else None))
        return result

    def infer(self, questions, train):
        out=[None]*len(questions)
        missing=[]
        for j,q in enumerate(questions):
            if train or q not in self.cache:
                missing.append(j)
            else:
                out[j]=self.cache[q]
        missing.sort(key=lambda j:len(questions[j]))
        for start in range(0,len(missing),self.args.inference):
            idx=missing[start:start+self.args.inference]
            generated=self.rules([questions[j] for j in idx],train)
            for j,res in zip(idx,generated,strict=True):
                if not train:
                    if len(self.cache)>35000:self.cache.clear()
                    self.cache[questions[j]]=res
                out[j]=res
        return out

    def play(self, games, train=False, blank=False, tick=0):
        active=list(games)
        assert not (train and blank)
        for g in active:
            g.notes=[]
            g.raw=[]
        steps=0
        start=time.time()
        while active:
            items=[snapshot(g.e) for g in active]
            questions=[q for row,q in items]
            rules=self.infer(questions,train) if not blank else [("",[],None)]*len(active)
            words=[action_prompt(row,res[0]) for (row,_),res in zip(items,rules,strict=True)]
            enc=[self.p.encode(text,row["options"]) for text,(row,_) in zip(words,items,strict=True)]
            logits=self.p.predict(enc)
            still=[]
            for i,g in enumerate(active):
                row,q=items[i]
                rule,ids,old=rules[i]
                if train:
                    g.raw.append((self.tok.encode(self.p.start+q+self.p.end,add_special_tokens=False),
                                  ids,old,enc[i]))
                note=dict(rule=rule,n=len(ids),stop=bool(ids and ids[-1] in self.end_ids),
                          history=sha(q),decision=sha(words[i]))
                if train:
                    note.update(token_ids=ids,old_rule_logp=old,assessment=training_score(g.e,rule))
                state=g.move(row,logits[i],temperature=self.args.temperature if train else 0.,avoid=True,keep=train)
                if train:
                    r,c,penalty,action_probs=g.rows[-1]
                    note.update(letter=c,old_action_logp=action_probs[list(r["options"]).index(c)])
                g.notes.append(note)
                if state=="running":still.append(g)
            old_steps=steps
            steps+=len(active)
            active=still
            if tick and (steps//tick!=old_steps//tick or not active):
                print("Progress",steps,"actions",len(active),"active",sum(g.status=="advance" for g in games),
                      "wins",len(self.cache),"cached histories",round(time.time()-start,1),"s",flush=True)
        return games


def record(g):
    r=g.record()
    assert len(g.notes)==len(r["steps"])
    return dict(**r,notes=g.notes)


def evaluate(agent,root,split,k,blank=False):
    folder=root/("blind" if blank else "language")
    dest=folder/(split+("-tail"+str(k) if k else "-full")+".json")
    ids=keys(split)
    if dest.is_file():
        rows=read_json(dest)
    else:
        print("Evaluate",folder,split,k,len(ids),flush=True)
        games=[Game(key,k,agent.args.seed) for key in ids]
        agent.play(games,blank=blank,tick=600)
        rows=[record(g) for g in games]
        save(dest,rows)
    assert [r["key"] for r in rows]==ids and all(r["tail"]==k for r in rows)
    result=summary(rows)
    print("Scores",folder,split,k,[(x,y["wins"],y["n"]) for x,y in result.items()],flush=True)
    return result


def language_loss(policy,batch,args):
    # The decoder receives each sampled rule token only AFTER scoring that token.
    seq=[b["prefix"]+b["ids"][:-1] for b in batch]
    width=((max(map(len,seq))+31)//32)*32
    inputs=torch.tensor([x+[policy.tok.pad_token_id]*(width-len(x)) for x in seq],device="cuda")
    hid=policy.net.model(input_ids=inputs,use_cache=False).last_hidden_state
    parts=[hid[j,len(row["prefix"])-1:len(seq[j])] for j,row in enumerate(batch)]
    chosen=torch.cat(parts,0)
    logits=policy.net.lm_head(chosen).float()/args.rule_temp
    ids=torch.tensor([tok for r in batch for tok in r["ids"]],device="cuda")
    old=torch.tensor([val for r in batch for val in r["old_rule"]],device="cuda")
    weights=torch.tensor([r["rule_weight"]*args.rule_weight/len(r["ids"]) for r in batch for _ in r["ids"]],device="cuda")
    logp=-F.cross_entropy(logits,ids,reduction="none")
    return -(logp*weights).sum(), (logp.detach()-old).abs()


def move_loss(policy,batch,args):
    scores=policy.logits([b["encoded"] for b in batch])
    penalty=torch.tensor([b["penalty"] for b in batch],device="cuda")
    logp=F.log_softmax((scores-penalty)/args.temperature,dim=-1)
    labels=torch.tensor([b["target"] for b in batch],device="cuda")
    chosen=logp[torch.arange(len(batch),device="cuda"),labels]
    old=torch.tensor([b["old_action"] for b in batch],device="cuda")
    weights=torch.tensor([b["action_weight"] for b in batch],device="cuda")
    return -(chosen*weights).sum(), (chosen.detach()-old).abs()
