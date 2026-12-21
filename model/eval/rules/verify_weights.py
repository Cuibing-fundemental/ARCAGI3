"""CPU verification of local LoRA copies against hashes computed on the training host."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
EXPECTED={"general":"f1910df51933923b3df80643ccf92b79845f3e2a0f4091f6cc3ad2c80456fa26",
          "known":"e6f80e5d6c711441843f5388836c68a79aec9e3dbefd5ab7df5ba1f3ab305201"}


def verify(key):
    folder=ROOT/"adapters"/key
    cfg=json.loads((folder/"adapter_config.json").read_text())
    assert cfg["r"]==16 and cfg["peft_type"]=="LORA" and cfg["lora_alpha"]==32
    raw=(folder/"adapter_model.safetensors").read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==EXPECTED[key],digest
    start=8+int.from_bytes(raw[:8],"little")
    header=json.loads(raw[8:start])
    header.pop("__metadata__",None)
    assert len(header)==352
    count=0
    for name,d in sorted(header.items(),key=lambda kv:kv[1]["data_offsets"][0]):
        left,right=d["data_offsets"]
        assert left==4*count and d["dtype"]=="F32" and 16 in d["shape"]
        a=np.frombuffer(raw,dtype="<f4",count=(right-left)//4,offset=start+left).reshape(d["shape"])
        assert np.isfinite(a).all() and np.count_nonzero(a)>0,name
        count+=a.size
    assert start+count*4==len(raw) and count==27918336
    return dict(sha256=digest,bytes=len(raw),parameters=count,tensors=len(header))


if __name__=="__main__":
    pairs={name:verify(name) for name in EXPECTED}
    print(json.dumps(pairs,indent=2))
    (ROOT/"results"/"weights.json").write_text(json.dumps(pairs,indent=2))
