"""Collect completed experiment outputs on the Windows host and verify with local WSL."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
HOST="autodl-vision"
ROOT="/root/autodl-tmp/cby/ARCAGI3/pass-20261215"
JOBS={"main4":"learn4","main9":"study9","repeat4":"rep4","repeat9":"rep9","oriented":"oriented"}
STAGES=("dev","base","sft","weights","rl","checks")
SSH=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12",HOST]

def remote(cmd):
    result=subprocess.run(SSH+[f"set -e; cd {ROOT}; source ../train_env.sh; cd {ROOT}; "+cmd],check=True,stdout=subprocess.PIPE,text=True)
    return result.stdout

def local(cmd):
    prefix="set -euo pipefail; cd pass-study; export PY=../../../benchmark/pipeline-new/.venv/bin/python OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; "
    subprocess.run(["wsl","-d","Ubuntu","--exec","bash","-lc",prefix+cmd],cwd=HERE.parent,check=True)

def pull(name,stage):
    folder=f"runs/{name}"
    aid=f"{name}-{stage}.tar.gz"
    guard=""
    exclude="--exclude='*.safetensors' --exclude='*.bin' "
    if stage=="dev":
        guard=f"test -f {folder}/epoch3/dev.json; epoch=$($PY -c \"import json; x=json.load(open('{folder}/selection.json')); assert len(x['scores'])==3; print(x['epoch'])\"); "
        include=folder+"/{selection.json,sft-config.json,sft-log.json,epoch[123]/*.json} "+folder+"/epoch$epoch/adapter_model.safetensors"
        exclude=""
    elif stage=="weights":
        guard=f"test -f {folder}/rl/reset/adapter_model.safetensors; "
        include=folder+"/rl/{reset,rollouts,args.json,training.json}"
        exclude=""
    elif stage=="checks":
        guard=f"test -s {folder}/checks/rl/sample-8175.json; "
        include=folder+"/checks"
    else:
        guard=f"test -s {folder}/{stage}/train-easy.json; "
        include=f"{folder}/{stage}"
    digest=remote(guard+f"tar -czf {aid} {exclude}{include}; sha256sum {aid}").strip().split()[0]
    target=HERE/aid
    subprocess.run(["scp","-q","-o","BatchMode=yes",f"{HOST}:{ROOT}/{aid}","pass-study/"+aid],cwd=HERE.parent,check=True)
    actual=hashlib.sha256(target.read_bytes()).hexdigest()
    if digest!=actual: raise ValueError("Archive digest mismatch")
    with tarfile.open(target,"r:gz") as archive:
        members=archive.getmembers()
        if not members: raise ValueError("Empty archive")
        for item in members:
            path=PurePosixPath(item.name)
            if not (item.isfile() or item.isdir()) or path.parts[:2]!=("runs",name) or ".." in path.parts or "\\" in item.name:
                raise ValueError("Unexpected archive member")
            if item.isfile() and path.suffix not in {".json",".md",".safetensors"}:
                raise ValueError("Unexpected file type")
    print("Verified archive",aid,actual,len(members),"entries",flush=True)
    local(f"tar xzf {aid}")

def verify(name,stage):
    path=f"runs/{name}"
    log=f"verify-{name}-{stage}.log"
    if stage=="dev":
        cmd=f"$PY verify.py --options {path}/epoch{{1,2,3}} > {log} 2>&1; cat {path}/selection.json; echo; sha256sum {path}/epoch*/adapter_model.safetensors; tail -1 {log}"
    elif stage=="weights":
        cmd=f"$PY verify_rl.py --options {path} > {log} 2>&1; tail -1 {log}; $PY weights.py {path}"
    elif stage=="checks":
        cmd=f"$PY verify_checks.py --options {path} > {log} 2>&1; tail -2 {log}; $PY effects.py > effects.log; $PY audit_results.py --checks {name}"
    else:
        cmd=f"$PY verify.py --options {path}/{stage} > {log} 2>&1; head -1 {log}; $PY analyze.py > analyze.log; $PY review.py > review.log; tail -1 review.log"
        if stage=="rl":
            cmd+=f"; $PY weights.py {path}; $PY audit_results.py {name}; $PY cases.py > cases.log; $PY shifts.py > shifts.log; $PY switch_readout.py > switch_readout.log; $PY effects.py > effects.log; $PY evidence.py > evidence.log; grep '^Prefix {name}' evidence.log"
    local(cmd)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=list(JOBS))
    p.add_argument("stages",choices=STAGES,nargs="+")
    p.add_argument("--local-only",action="store_true")
    args=p.parse_args()
    for stage in args.stages:
        print("Processing",args.job,stage,flush=True)
        if not args.local_only: pull(args.job,stage)
        verify(args.job,stage)

if __name__=="__main__":
    main()
