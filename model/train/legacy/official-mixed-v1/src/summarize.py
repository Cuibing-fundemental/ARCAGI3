from mixed_env import *
from collections import Counter,defaultdict
from safetensors import safe_open
import torch
def metrics(rr):
    acts=[a for r in rr for a in r['actions']]
    turns=[t for r in rr for t in r['turns']]
    return dict(n=len(rr),wins=sum(r['reward'] for r in rr),episodes_with_actions=sum(bool(r['actions']) for r in rr),
        episodes_with_click=sum(any(a>=4096 for a in r['actions']) for r in rr),clicks=sum(a>=4096 for a in acts),
        actions=len(acts),tool_calls=len(turns),calls_with_action=sum(bool(t['actions']) for t in turns),states=dict(Counter(r['state'] for r in rr)),
        win_ids=[r['key'] for r in rr if r['reward']])
def paired(a,b):
    x=set(a['win_ids']);y=set(b['win_ids'])
    return dict(gained=sorted(y-x),lost=sorted(x-y),retained=sorted(x&y))
def summarize():
    stages=['base','sft','grpo']; cov=read_json(RUN/'data/coverage.json');keys=cov['test_ids']
    family=sorted({k.split('-')[0] for k in keys}); models={};families={};sets={}
    for stage in stages:
        rr=rows(f'results/{stage}_test.jsonl')
        assert len(rr)==len(keys) and {r['key'] for r in rr}==set(keys)
        models[stage]=metrics(rr)
        for f in family:families.setdefault(f,{})[stage]=metrics([r for r in rr if r['family']==f])
        for s in 'abc':sets.setdefault(s,{})[stage]=metrics([r for r in rr if r['key'].split('-')[1]=='set'+s])
    pairs={a+'_to_'+b:paired(models[a],models[b]) for a,b in [('base','sft'),('sft','grpo'),('base','grpo')]}
    data=rows('data/sft.jsonl');su=rows('results/sft_updates.jsonl');gu=rows('results/grpo_updates.jsonl')
    assert sorted(r['key'] for r in data)==sorted(k for u in su for k in u['keys'])
    schedule=read_json(RUN/'data/grpo_schedule.json');anchors=read_json(RUN/'data/anchors.json')
    groups=defaultdict(list)
    with (RUN/'results/grpo_rollouts.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);groups[row['key']].append((row['index'],row['reward']))
    assert len(groups)==len(schedule)==len({k for u in gu for k in u['keys']})==183
    assert all(sorted(i for i,_ in l)==list(range(4)) for l in groups.values())
    assert sum(u['mixed'] for u in gu)==sum(len(set(x[1] for x in g))>1 for g in groups.values())
    resources={k:read_json(RUN/f'results/{k}_resources.json') for k in ['base_test','sft_train','sft_test','grpo_train','grpo_test']}
    replay={k:read_json(RUN/f'results/{k}_replay_check.json') for k in stages}
    checks=read_json(RUN/'data/input_checks.json')
    train=dict(official_by_family=cov['official'],sft_examples=len(data),sft_clicks=sum(r['action']>=4096 for r in data),sft_steps=len(su),
        grpo_levels=len(groups),grpo_samples=sum(len(g) for g in groups.values()),grpo_batches=len(gu),grpo_optimizer_steps=sum(u['mixed']>0 for u in gu),
        groups_with_reward_variation=sum(u['mixed'] for u in gu),groups_all_win=sum(all(x[1] for x in g) for g in groups.values()),
        groups_zero_win=sum(not any(x[1] for x in g) for g in groups.values()),grpo_wins=sum(x[1] for g in groups.values() for x in g),
        near_goals=sum(r['near'] for r in schedule),verified_paths=sum(a['verified'] for a in anchors.values()),
        human_reset_matches=sum(a['human_first_matches'] for a in anchors.values()),
        test_reset_in_sft_frames=len(set(checks['designed_initials'].values())&set(r['frame'] for r in data)),
        test_reset_in_official_resets=len(checks['intersecting_initials']))
    for near in (True,False):
        g=[groups[r['key']] for r in schedule if r['near']==near]
        train['near' if near else 'entry']=dict(levels=len(g),samples=sum(map(len,g)),wins=sum(w for l in g for _,w in l))
    a=RUN/'results/sft_adapter/adapter_model.safetensors';b=RUN/'results/grpo_adapter/adapter_model.safetensors'
    with safe_open(a,framework='pt',device='cpu') as x,safe_open(b,framework='pt',device='cpu') as y:
        assert set(x.keys())==set(y.keys())
        train['adapter_tensors']=len(x.keys());train['changed_adapter_tensors']=sum(not torch.equal(x.get_tensor(k),y.get_tensor(k)) for k in x.keys())
        train['trainable_parameters']=sum(x.get_tensor(k).numel() for k in x.keys())
    save('results/summary.json',dict(stages=models,by_family=families,by_set=sets,paired=pairs,training=train,resources=resources,replay=replay))
    print('Summary ready',flush=True)
if __name__=='__main__':summarize()
