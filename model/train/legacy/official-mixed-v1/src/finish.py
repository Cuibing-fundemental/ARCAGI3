from mixed_env import *
from verify_test import check
from summarize import summarize
from time import sleep
def render():
    s=read_json(RUN/'results/summary.json');p=s['paired'];t=s['training'];v=dict(t)
    stages=['base','sft','grpo'];labels=['Qwen3.5-4B','SFT','SFT + GRPO']
    def line(items):return '| '+' | '.join(map(str,items))+' |'
    v['overall']='\n'.join(line([name,str(r['wins'])+'/270',f"{r['wins']/r['n']:.2%}",r['episodes_with_actions'],
        r['episodes_with_click'],str(r['clicks'])+' / '+str(r['actions'])]) for key,name in zip(stages,labels) for r in [s['stages'][key]])
    v['families']='\n'.join(line([f.upper(),group['base']['n'],*(group[k]['wins'] for k in stages)]) for f,group in s['by_family'].items())
    v.update(bs_gain=len(p['base_to_sft']['gained']),bs_loss=len(p['base_to_sft']['lost']),sg_gain=len(p['sft_to_grpo']['gained']),sg_loss=len(p['sft_to_grpo']['lost']),
        start_count=t['entry']['levels'],near_wins=t['near']['wins'],entry_wins=t['entry']['wins'],entry_n=t['entry']['samples'],near_n=t['near']['samples'])
    v['resources']='\n'.join(line([k,f"{r['seconds']/60:.2f}",f"{r['allocated_mib']/1024:.2f}",f"{r['reserved_mib']/1024:.2f}"]) for k,r in s['resources'].items())
    v['hours']=f"{sum(r['seconds'] for r in s['resources'].values())/3600:.2f}"
    (RUN/'results/report.zh.md').write_text((RUN/'src/report-template.zh.md').read_text().format(**v))
if __name__=='__main__':
    for stage in ['base','sft','grpo']:
        while not (RUN/f'results/{stage}_test_resources.json').exists():sleep(15)
        report=check(stage);save(f'results/{stage}_replay_check.json',report);print('Verified',stage,report,flush=True)
    summarize();render();print('Report ready',flush=True)
