if __name__=='__main__':
    from preset_entry import dispatch
    dispatch(__file__)

from pathlib import Path
import sys,subprocess,os,time
run=Path.cwd()
while not (run/'logs/model.ready').exists():
    pid=int((run/'logs/model.pid').read_text())
    os.kill(pid,0)
    if Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':raise RuntimeError('Weight verification stopped')
    time.sleep(3)
jobs=[('smoke',[], 'smoke','smoke_resources'),('learn',['sft'],'sft_train','sft_train_resources'),('learn',['grpo'],'grpo_train','grpo_train_resources')]
for stage in ['base','sft','grpo']:
    jobs.extend([('policy',[stage],stage+'_test',stage+'_test_resources'),('verify_test',[stage],stage+'_replay',stage+'_replay_check')])
jobs.extend([('trajectory_counts',[],'trajectory_counts','trajectory_counts'),('describe_actions',[],'describe_actions','selected_trajectories'),('summarize',[],'summarize','summary')])
for script,args,log,marker in jobs:
    if (run/f'results/{marker}.json').exists():continue
    print('Starting',log,flush=True)
    with (run/f'logs/{log}.log').open('a') as f:
        subprocess.run([sys.executable,'-u',f'src/{script}.py',*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed',log,flush=True)
