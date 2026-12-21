import os,sys,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def run(script,stage,log):
    print('Starting',stage,flush=True)
    with open('logs/'+log+'.log','a') as f:
        subprocess.run([sys.executable,'-u','src/'+script+'.py',stage],stdout=f,stderr=subprocess.STDOUT,check=True)
def waitfile(path,pid_file):
    while not Path(path).exists():
        try: os.kill(int(Path(pid_file).read_text()),0)
        except ProcessLookupError: raise RuntimeError('Missing prerequisite: '+path)
        time.sleep(10)
waitfile('data/official_paths.json','logs/prepare.pid')
run('anchors','anchors','anchors')
waitfile('results/base_test_resources.json','logs/base.pid')
for script,stage,log,done in [('learn','sft','sft_train','sft_train'),('policy','sft','sft_test','sft_test'),('learn','grpo','grpo_train','grpo_train'),('policy','grpo','grpo_test','grpo_test')]:
    if not Path('results/'+done+'_resources.json').exists():run(script,stage,log)
print('Completed all stages',flush=True)
