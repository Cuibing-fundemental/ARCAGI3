"""Run the three action policies sequentially on the original locked evaluation panel."""
import os
import subprocess
import sys
import time
from pathlib import Path
from balanced_data import ROOT, OLD, digest, read, write

def lock_panel():
    # No predictions enter this selection. Preserve the 174-case panel as the primary analysis.
    data=read(OLD/"test.json")
    candidates=[]
    for s in data:
        if s["a"]==s["b"]:continue
        for r in data:
            if r["a"]!=r["b"] or s["key"]!=r["key"] or s["a"]!=r["a"]:continue
            if s["second"]["board"]==r["second"]["board"]:continue
            if sorted(s["second"]["legal"])!=sorted(r["second"]["legal"]):continue
            candidates.append((abs(s["step"]-r["step"]),s["id"],r["id"]))
    used=set();pairs=[]
    for _,s,r in sorted(candidates):
        if s not in used and r not in used:
            used.update((s,r))
            pairs.append([s,r])
    info=read(ROOT/"data-info.json")
    assert digest(OLD/"test.json")==info["test_sha"] and len(data)==174
    write(ROOT/"panel-lock.json",dict(test_sha=info["test_sha"],n=174,subset=pairs))
    print("Locked panel and matched subset",len(data),len(pairs),flush=True)

def run():
    os.chdir(ROOT)
    lock_panel()
    pid=int((ROOT/"train.pid").read_text())
    while not (ROOT/"training.json").exists():
        state=Path(f"/proc/{pid}/stat")
        if not state.exists() or state.read_text().split()[2]=="Z":
            raise RuntimeError("Training stopped before saving the adapter")
        time.sleep(8)
    for stage in ("sft","pair","balanced"):
        if not (ROOT/(stage+"-resources.json")).exists():
            with open(stage+".log","a") as log:
                subprocess.run([sys.executable,"-u","evaluate.py",stage],stdout=log,stderr=subprocess.STDOUT,check=True)
        print("Finished",stage,flush=True)
    subprocess.run([sys.executable,"-u","summarize.py"],check=True)

if __name__=="__main__":run()

