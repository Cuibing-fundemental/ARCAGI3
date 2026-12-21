"""Build a small, verified PEFT adapter package without base weights or teacher text."""
from zipfile import ZipFile, ZIP_DEFLATED
import os
import hashlib
from common9 import OUT, HOME, read_json, sha

def main():
    os.umask(0o077)
    path=OUT/"train/cot"
    package=OUT/"qwen35-9b-full-cot-lora.zip"
    tmp=package.with_suffix(".part")
    selected=read_json(path/"selection.json")["chosen"]
    assert selected["sha"]==sha(path/"final"/"adapter_model.safetensors")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as z:
        for name in ["adapter_model.safetensors","adapter_config.json"]:
            z.write(path/"final"/name,name)
        for name in ["protocol.json","selection.json","log.json"]:
            z.write(path/name,"training/"+name)
        z.write(HOME/"adapter-readme.md","README.md")
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("adapter_model.safetensors")).hexdigest()==selected["sha"]
    tmp.replace(package)
    print("Verified adapter",package,package.stat().st_size,sha(package))

if __name__=="__main__":
    main()
