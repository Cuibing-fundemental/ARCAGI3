import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(os.environ["ROOT"])
model=root/"models/modelscope/Qwen3.5-4B"
download_pid=int(sys.argv[1])

def process_running(pid):
    f=Path(f"/proc/{pid}/stat")
    return f.exists() and f.read_text().split()[2]!="Z"

def query(option,columns):
    return subprocess.check_output(["nvidia-smi",f"--query-{option}={columns}","--format=csv,noheader,nounits"],text=True)

while process_running(download_pid):
    time.sleep(3)
shards=sorted(model.glob("*.safetensors"))
assert len(shards)==2 and not list(model.glob("*.incomplete")), "Download incomplete"
import hashlib
metadata=json.loads((root/"data/modelscope-files.json").read_text())
sources=[]
for shard in shards:
    row=next(r for r in metadata if r["Path"]==shard.name)
    expected_sha=row.get("Sha256") or row.get("sha256") or row.get("Sha256Hash") or row.get("hash")
    with shard.open("rb") as f:
        actual=hashlib.file_digest(f,"sha256").hexdigest()
    if expected_sha and len(expected_sha)==64: assert actual==expected_sha
    assert row.get("Size",row.get("size"))==shard.stat().st_size
    sources.append({"file":shard.name,"bytes":shard.stat().st_size,"sha256":actual,"hub_file":row})
(root/"data/modelscope-provenance.json").write_text(json.dumps({"model_id":"Qwen/Qwen3.5-4B","revision_file":(model/".mv").read_text() if (model/".mv").exists() else None,"shards":sources},indent=2))
from safetensors import safe_open
expected=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
for shard in shards:
    with safe_open(shard,framework="numpy") as data:
        assert set(data.keys())=={k for k,v in expected.items() if v==shard.name}
gpu=0
line=next(r for r in csv.reader(query("gpu","index,memory.used,utilization.gpu").splitlines()) if int(r[0])==gpu)
if int(line[1])>1024:
    raise RuntimeError(f"GPU {gpu} is occupied at launch: {line}")
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE="1")
start=time.time()
with (root/"logs/training.log").open("x") as log, (root/"logs/gpu.csv").open("x",buffering=1) as monitor:
    job=subprocess.Popen([sys.executable,"src/train.py"],env=env,stdout=log,stderr=subprocess.STDOUT)
    (root/"logs/training.pid").write_text(str(job.pid))
    writer=csv.writer(monitor)
    writer.writerow(["unix","gpu","device_used_mib","util_percent","watts","process_used_mib"])
    while job.poll() is None:
        r=next(r for r in csv.reader(query("gpu","index,memory.used,utilization.gpu,power.draw").splitlines()) if int(r[0])==gpu)
        prows=list(csv.reader(query("compute-apps","pid,used_gpu_memory").splitlines()))
        pm=next((int(v[1]) for v in prows if int(v[0])==job.pid),0)
        writer.writerow([time.time(),*r,pm])
        time.sleep(1)
    end=time.time()
(root/"logs/process.json").write_text(json.dumps(dict(pid=job.pid,start=start,end=end,seconds=end-start,returncode=job.returncode)))
sys.exit(job.returncode)
