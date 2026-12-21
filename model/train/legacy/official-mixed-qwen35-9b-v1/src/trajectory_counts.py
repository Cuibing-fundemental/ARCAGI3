from mixed_env import *
m={r['solo_id']:r for r in read_json(ROOT/'data/manifest.json')}
out={}
for stage in sys.argv[1:] or ['base','sft','grpo']:
    rr=rows(f'results/{stage}_test.jsonl')
    def counts(rs):
        return dict(episodes=len(rs),wins=sum(r['reward'] for r in rs),attempted_click_episodes=sum(any('MOUSE' in t['code'].upper() for t in r['turns']) for r in rs),
            click_episodes=sum(any(a>=4096 for a in r['actions']) for r in rs),clicks=sum(a>=4096 for r in rs for a in r['actions']),
            multi_action_calls=sum(len(t['actions'])>1 for r in rs for t in r['turns']),turns=sum(len(r['turns']) for r in rs),
            any_action_episodes=sum(bool(r['actions']) for r in rs),
            repeated_action_only=sum(len(r['actions'])>=2 and len(set(r['actions']))==1 for r in rs),
            noop_turns=sum(t['before']==t['after'] and bool(t['actions']) for r in rs for t in r['turns']))
    out[stage]=dict(all=counts(rr),cd82=counts([r for r in rr if r['family']=='cd82']),
        path_over_12=counts([r for r in rr if m[r['key']]['bfs_steps']>12]),
        path_at_most_12=counts([r for r in rr if m[r['key']]['bfs_steps']<=12]))
save('results/trajectory_counts.json',out)
print('Trajectory counts ready',list(out))
