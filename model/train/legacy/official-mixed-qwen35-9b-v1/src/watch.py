from pathlib import Path
import time,sys
p=Path('logs/run.log');last={}
while True:
    state=p.read_text()
    if 'Traceback' in state:
        print(state[-900:],flush=True);sys.exit(2)
    if Path('results/report.zh.md').exists():
        print('Report ready',flush=True);break
    if not state:time.sleep(5);continue
    line=state.strip().splitlines()[-1]
    if last.get('state')!=line:
        print(line,flush=True);last['state']=line
    stage=line.split()[-1];q=Path('logs')/(stage+'.log')
    if q.exists():
        with q.open('rb') as f:
            f.seek(max(0,q.stat().st_size-1500));lines=f.read().decode(errors='replace').splitlines()
        if lines:
            line=lines[-1]
            if line.startswith(('SFT','GRPO','Evaluated')) and last.get(stage)!=line:print(line,flush=True);last[stage]=line
    time.sleep(15)
