from mixed_env import *
from collections import Counter
out={}
for stage in ['base','sft','grpo']:
    rr=rows(f'results/{stage}_test.jsonl')
    def describe(r):
        return dict(key=r['key'],actions=r['actions'],reward=r['reward'],terminal=r['state'])
    cd=[r for r in rr if r['family']=='cd82']
    out[stage]=dict(
        cd82_first=dict(Counter(native_code(r['actions'][0]) if r['actions'] else 'NONE' for r in cd)),
        cd82_c1=describe(next(r for r in cd if r['key']=='cd82-setc-l01')),
        episodes_at_least_two_actions=sum(len(r['actions'])>=2 for r in rr),
        multi_action_episodes=sum(len(set(r['actions']))>=2 for r in rr),
        solved=[describe(r) for r in rr if r['reward']])
sft=rows('data/sft.jsonl')
out['official_cd82_sft']=dict(examples=sum(r['key'].startswith('cd82-') for r in sft),
                              clicks=sum(r['key'].startswith('cd82-') and r['action']>=4096 for r in sft))
save('results/selected_trajectories.json',out)
print('Selected trajectories ready')
