"""Run the matched diagnostics when the new adapter is ready."""
from pathlib import Path
import os
import subprocess
import sys
import time
from prepare_pairs import HERE
os.chdir(HERE)
pid = int((HERE / "trainer.pid").read_text())
while not (HERE / "training.json").exists():
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists() or stat.read_text().split()[2] == "Z":
        raise RuntimeError("Training stopped before saving the adapter")
    time.sleep(6)
for stage in ("base","sft","pair"):
    if not (HERE / (stage+"-resources.json")).exists():
        with open(stage+".log","a") as out:
            subprocess.run([sys.executable,"-u","diagnose.py",stage],stdout=out,stderr=subprocess.STDOUT,check=True)
    print("Verified stage",stage,flush=True)
subprocess.run([sys.executable,"-u","report.py"],check=True)

