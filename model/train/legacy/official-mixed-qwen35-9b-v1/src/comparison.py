from pathlib import Path
import json
run=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
old=run.parent/'official-mixed-v1'
stages=['base','sft','grpo']
report={}
def action_switch(r):return len(set(r['actions']))>1
for stage in stages:
    pair=[rows(d/f'results/{stage}_test.jsonl') for d in (old,run)]
    assert [r['key'] for r in pair[0]]==[r['key'] for r in pair[1]] and len(pair[1])==270
    models=[]
    for rr in pair:
        cd=[r for r in rr if r['family']=='cd82']
        models.append(dict(turns=sum(len(r['turns']) for r in rr),turns_at_cap=sum(t['tokens']==128 for r in rr for t in r['turns']),syntax_errors=sum('SyntaxError' in t['feedback'] for r in rr for t in r['turns']),executed_actions=sum(len(r['actions']) for r in rr),wins=sum(r['reward'] for r in rr),two_or_more=sum(len(r['actions'])>=2 for r in rr),
            switched=sum(map(action_switch,rr)),switched_and_won=sum(r['reward'] and action_switch(r) for r in rr),
            click_episodes=sum(any(a>=4096 for a in r['actions']) for r in rr),cd82_click_episodes=sum(any(a>=4096 for a in r['actions']) for r in cd),
            cd82_wins=sum(r['reward'] for r in cd)))
    a,b=({r['key'] for r in rr if r['reward']} for rr in pair)
    report[stage]=dict(qwen4b=models[0],qwen9b=models[1],gained=sorted(b-a),lost=sorted(a-b),retained=sorted(a&b))
(run/'results/comparison.json').write_text(json.dumps(report,indent=2)+'\n')
s=read(run/'results/summary.json');t=s['training'];resources=s['resources'];v=dict()
v.update(base_turns=report['base']['qwen9b']['turns'],base_at_cap=report['base']['qwen9b']['turns_at_cap'],base_syntax=report['base']['qwen9b']['syntax_errors'],base_actions=report['base']['qwen9b']['executed_actions'])
v['table']='\n'.join('| '+' | '.join(str(x) for x in [label,a['wins'],b['wins'],str(b['switched'])+'/'+str(b['two_or_more']),b['switched_and_won'],b['click_episodes'],b['cd82_click_episodes']])+' |' for k,label in zip(stages,['Base','SFT','SFT + GRPO']) for a,b in [(report[k]['qwen4b'],report[k]['qwen9b'])])
v.update(train_minutes=round((resources['sft_train']['seconds']+resources['grpo_train']['seconds'])/60,1),total_hours=round(sum(r['seconds'] for r in resources.values())/3600,2),peak=round(max(r['allocated_mib'] for r in resources.values())/1024,2),
    entry=t['entry']['wins'],entry_n=t['entry']['samples'],near=t['near']['wins'],near_n=t['near']['samples'],updates=t['grpo_optimizer_steps'],
    gained=len(report['grpo']['gained']),lost=len(report['grpo']['lost']),kept=len(report['grpo']['retained']))
(run/'results/report.zh.md').write_text((run/'src/report-template.zh.md').read_text().format(**v))
print('Comparison and report ready')
