"""Build and check a portable private experiment bundle. The base model stays external."""
from pathlib import Path
import hashlib
import json
import zipfile
from verify_weights import EXPECTED,verify

ROOT=Path(__file__).resolve().parent


def run():
    destination=ROOT/"ARC3-rule-sft.zip"
    weights={name:verify(name) for name in EXPECTED}
    include=[]
    for pattern in ["*.py","*.md","*.html","*.sh","*.json","replay.log","adapters/*/*","results/**/*.json",
                    "data/**/*","cache/*.npz"]:
        include.extend(p for p in ROOT.glob(pattern) if p.is_file() and p.name!="manifest.sha256")
    include=sorted(set(include))
    checks=[]
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        for path in include:
            name=path.relative_to(ROOT).as_posix()
            content=path.read_bytes()
            checks.append(hashlib.sha256(content).hexdigest()+"  "+name)
            compress=zipfile.ZIP_STORED if path.suffix in (".npz",".safetensors") else zipfile.ZIP_DEFLATED
            bundle.writestr("rule-sft/"+name,content,compress_type=compress)
        manifest="\n".join(checks)+"\n"
        bundle.writestr("rule-sft/manifest.sha256",manifest)
        (ROOT/"manifest.sha256").write_text(manifest,encoding="utf-8")
    with zipfile.ZipFile(destination) as bundle:
        assert bundle.testzip() is None
        for k in weights:
            assert hashlib.sha256(bundle.read(f"rule-sft/adapters/{k}/adapter_model.safetensors")).hexdigest()==EXPECTED[k]
    print("Verified bundle",len(include),destination.stat().st_size,hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__=="__main__":
    run()
