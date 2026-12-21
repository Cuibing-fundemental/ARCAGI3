"""Read local LoRA files and verify numeric updates independent of PyTorch."""
from world import HERE, read_json, save
import hashlib, numpy as np, json, sys

def read(path):
    with path.open("rb") as f:
        n=int.from_bytes(f.read(8),"little")
        header=json.loads(f.read(n))
        data=f.read()
    result={}
    for key,value in sorted(header.items()):
        if key=="__metadata__": continue
        start,end=value["data_offsets"]
        dtype=value["dtype"]
        raw=np.frombuffer(data[start:end],{"F32":"<f4","F16":"<f2","BF16":"<u2"}[dtype])
        a=(raw.astype(np.uint32)<<16).view(np.float32) if dtype=="BF16" else raw.astype(np.float32)
        assert np.isfinite(a).all() and a.size==np.prod(value["shape"])
        result[key]=a
    return result

def report(path):
    selected=read_json(path/"selection.json")["epoch"]
    files=[p/"adapter_model.safetensors" for p in (path/f"epoch{selected}",path/"rl/reset")]
    raw=[read(p) for p in files]
    a,b=raw
    assert a.keys()==b.keys() and a.keys()
    original=sum(float(np.dot(v,v)) for v in a.values())
    change=sum(float(np.dot(a[k]-v,a[k]-v)) for k,v in b.items())
    result=dict(sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],arrays=len(a),
                changed=sum(not np.array_equal(v,b[k]) for k,v in a.items()),count=sum(v.size for v in a.values()),
                norm_ratio=(change/original)**.5)
    assert result["changed"]>0
    save(path/"weights.json",result)
    print(path.name,result,flush=True)
if __name__=="__main__":
    for arg in sys.argv[1:]: report(HERE/arg)
