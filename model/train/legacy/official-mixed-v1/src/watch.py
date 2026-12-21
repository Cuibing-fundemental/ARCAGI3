from pathlib import Path
import sys,time
logs=Path('logs'); completed=set()
stages=[('base_test','base'),('sft_train','sft_train'),('sft_test','sft_test'),('grpo_train','grpo_train'),('grpo_test','grpo_test')]
last={}
for tick in range(1440):
    for stage,log in stages:
        if stage in completed:continue
        if Path('results/'+stage+'_resources.json').exists():
            print('Completed',stage,flush=True);completed.add(stage);continue
        p=logs/(log+'.log')
        if not p.exists():continue
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-3000));tail=f.read().decode(errors='replace')
        line=tail.splitlines()[-1] if tail.splitlines() else ''
        if line and line!=last.get(stage):
            last[stage]=line
            if 'Traceback' in tail or line.startswith(('Evaluated','GRPO','SFT')):print(stage,line,flush=True)
        if 'Traceback (most recent call last)' in tail:
            print(tail[-1200:],flush=True);sys.exit(2)
    if Path('results/report.zh.md').exists():print('Report ready',flush=True);break
    ver=logs/'verify.log'
    if ver.exists() and 'Traceback' in ver.read_text()[-1500:]:print(ver.read_text()[-1500:]);sys.exit(2)
    time.sleep(10)
