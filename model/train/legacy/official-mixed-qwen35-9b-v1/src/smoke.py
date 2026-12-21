if __name__=='__main__':
    from preset_entry import dispatch
    dispatch(__file__)

from learn import *
start=time.time();tok,model=load('new');model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
params=[p for p in model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=1e-5)
data=rows('data/sft.jsonl')
r=max(data,key=lambda r:len(prompt(tok,r['observation'])))
pre=prompt(tok,r['observation']);out=tok.encode(r['code'],add_special_tokens=False)+[tok.eos_token_id]
model.train();loss=-logprob(model,pre,out).mean();loss.backward();norm=float(clip_grad_norm_(params,1))
assert norm>0 and math.isfinite(norm);opt.step();opt.zero_grad()
k=r['key'];a=read_json(RUN/'data/anchors.json')[k];eps=[]
for _ in range(4):
    e,g=training_start(k,a,True);eps.append(Play(k,e,g,6,True))
model.eval();rs=rollout(tok,model,eps,sample=True,turns=1);assert len(rs)==4
model.train()
for i,row in enumerate(rs):
    t=row['turns'][0];new=logprob(model,t['context'],t['generated']);old=torch.tensor(t['old_logp'],device='cuda')
    ratio=(new-old).exp();adv=1. if i%2 else -1.
    (-torch.min(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()/4).backward()
gn=float(clip_grad_norm_(params,1.));assert math.isfinite(gn) and gn>0
opt.step()
save('results/smoke.json',dict(key=k,prompt_tokens=len(pre),sft_norm=norm,group_norm=gn,group_size=4,artificial_advantages=True,used_for_training=False))
stats('smoke',start);print('Memory and gradient checks passed',flush=True)
