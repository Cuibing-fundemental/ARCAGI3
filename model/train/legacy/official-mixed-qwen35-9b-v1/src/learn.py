if __name__=='__main__':
    from preset_entry import dispatch
    dispatch(__file__)

import math,time
from torch.nn.utils import clip_grad_norm_
from policy import *

def logprob(model,pre,output):
    ids=torch.tensor([pre+output],device='cuda')
    scores=model(ids,use_cache=False,logits_to_keep=len(output)+1).logits[0,:-1].float()
    labels=ids[0,-len(output):]
    return scores.log_softmax(-1).gather(1,labels[:,None]).squeeze(1)

def sft():
    start=time.time()
    tok,model=load('new')
    data=rows('data/sft.jsonl');assert len({d['key'] for d in data})==183
    random.Random(1209).shuffle(data)
    model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    for i in range(0,len(data),8):
        part=data[i:i+8];opt.zero_grad();losses=[]
        for r in part:
            pre=prompt(tok,r['observation']); target=tok.encode(r['code'],add_special_tokens=False)+[tok.eos_token_id]
            loss=-logprob(model,pre,target).mean()
            (loss/len(part)).backward();losses.append(loss.item())
        norm=float(clip_grad_norm_(params,1.));assert math.isfinite(norm)
        opt.step()
        append('results/sft_updates.jsonl',dict(step=i//8,keys=[r['key'] for r in part],examples=len(part),loss=float(np.mean(losses))))
        if i%128==0:print('SFT',i,len(data),flush=True)
    model.save_pretrained(RUN/'results/sft_adapter')
    stats('sft_train',start)

def training_start(key,anchor,use_near):
    f,_,n=key.split('-');i=int(n[1:])-1
    e,g=official_start(f,i)
    assert hx(g)==anchor['initial_frame']
    if use_near:
        for code in anchor['prefix']:
            r=e.perform_action(arc_action(code),raw=True);g=r.frame[-1]
        assert hx(g)==anchor['anchor_frame']
    return e,np.asarray(g,dtype=np.uint8)

def grpo():
    start=time.time();tok,model=load('sft_train')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad];assert params
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
    anchors=read_json(RUN/'data/anchors.json');keys=sorted(anchors)
    random.Random(1210).shuffle(keys)
    # Alternate independent level-entry and replay-verified endgame starts within each family.
    idx={};warm={}
    for key in keys:
        family=key.split('-')[0];j=idx.get(family,0);idx[family]=j+1
        warm[key]=(j%2==0 and anchors[key]['verified'] and bool(anchors[key]['prefix']))
    save('data/grpo_schedule.json',[dict(key=k,near=warm[k]) for k in keys])
    for i in range(0,len(keys),4):
        model.eval();envs=[]
        for key in keys[i:i+4]:
            for _ in range(4):
                e,g=training_start(key,anchors[key],warm[key])
                envs.append(Play(key,e,g,6,True))
        torch.manual_seed(5319+i)
        outcomes=[]
        for offset in range(0,len(envs),4):
            outcomes.extend(rollout(tok,model,envs[offset:offset+4],sample=True,turns=6))
        mixed=0;ratio_stats=[]
        for j in range(0,len(outcomes),4):
            group=outcomes[j:j+4];rew=np.array([r['reward'] for r in group]);sd=rew.std()
            mixed+=int(sd>0)
            for k,r in enumerate(group):
                r.update(advantage=float((r['reward']-rew.mean())/(sd+1e-6)),index=k,batch=i//4,near=warm[r['key']])
                append('results/grpo_rollouts.jsonl',r)
        model.train();opt.zero_grad()
        for row in outcomes:
            a=row['advantage']
            if not a:continue
            num=sum(len(t['generated']) for t in row['turns'])
            for t in row['turns']:
                new=logprob(model,t['context'],t['generated'])
                old=torch.tensor(t['old_logp'],device='cuda')
                ratio=(new-old).exp();ratio_stats.append(ratio.mean().item())
                (-torch.min(a*ratio,a*ratio.clamp(.8,1.2)).sum()/(len(outcomes)*num)).backward()
        norm=0.
        if mixed:
            norm=float(clip_grad_norm_(params,1.));assert math.isfinite(norm) and norm>0
            opt.step()
        append('results/grpo_updates.jsonl',dict(batch=i//4,keys=keys[i:i+4],mixed=mixed,norm=norm,
                mean_ratio=float(np.mean(ratio_stats)) if ratio_stats else None))
        print('GRPO',i//4,sum(r['reward'] for r in outcomes),len(outcomes),mixed,flush=True)
    model.save_pretrained(RUN/'results/grpo_adapter');stats('grpo_train',start)
if __name__=='__main__':
    if sys.argv[1]=='sft':sft()
    elif sys.argv[1]=='grpo':grpo()
