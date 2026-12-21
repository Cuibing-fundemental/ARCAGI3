"""Wait for a single GPU, run both arms serially, and audit a single group if neither fits."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
D=Path(__file__).resolve().parent
os.chdir(D)
lock=(D/"job.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy()
env.update(HF_HUB_OFFLINE="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
fixed=None
def wait_card():
    global fixed
    last=None
    while True:
        lines=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()
        gpu=[s.split(", ") for s in lines]
        for i,name,free,util in gpu:
            if (fixed is None or i==fixed) and "5090" in name and int(free)>=22528:
                fixed=i
                return i
        if last is None or time.monotonic()-last>600:
            print("Waiting for GPU memory",[(s[0],s[2]) for s in gpu],flush=True)
            last=time.monotonic()
        time.sleep(25)

def run(arm):
    if (D/(arm+"-result.json")).exists():return
    env["CUDA_VISIBLE_DEVICES"]=wait_card()
    print("Starting",arm,"on GPU",fixed,flush=True)
    with open(arm+".log","a") as f:
        subprocess.run([sys.executable,"-u","fit.py",arm],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
for arm in ("A","B"):run(arm)
if all(json.loads((D/(a+"-result.json")).read_text())["final"]["train"]["metrics"]["pair_both"]<30 for a in ("A","B")):
    run("single-A")
    run("single-B")
print("Experiments complete",flush=True)

