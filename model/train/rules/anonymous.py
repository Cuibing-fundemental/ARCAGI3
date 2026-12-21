"""Export anonymous evaluation prompts and restore internal IDs locally."""
import sys
import json
import hashlib
from pathlib import Path
from prepare_inputs import rows, OUT

BLIND=OUT/"anonymous"


def mapping():
    result={}
    for name in ["blind","open","panel-examples","known-blind"]:
        data=rows(name)
        for i,r in enumerate(data):
            result[f"{name}-{i+1:04d}"]=r["id"]
    return result


def prepare():
    BLIND.mkdir(exist_ok=True)
    for name in ["blind","open","panel-examples","known-blind"]:
        data=rows(name)
        for i,r in enumerate(data):
            assert set(r) in ({"id","kind","labels","names","rows"},{"id","prompt"})
            r["id"]=f"{name}-{i+1:04d}"
        dest=BLIND/(name+".jsonl")
        dest.write_bytes("".join(json.dumps(r,separators=(",",":"))+"\n" for r in data).encode())
        print(name,len(data),hashlib.sha256(dest.read_bytes()).hexdigest())


def restore(folder):
    m=mapping()
    for p in folder.glob("*.json"):
        data=json.loads(p.read_text())
        if isinstance(data,list) and data and isinstance(data[0],dict) and data[0].get("id") in m:
            for r in data:
                r["id"]=m[r["id"]]
            p.write_text(json.dumps(data,indent=1))
            print(p,len(data))


if __name__=="__main__":
    if len(sys.argv)==1:
        prepare()
    else:
        for item in sys.argv[1:]:
            restore(Path(item))
