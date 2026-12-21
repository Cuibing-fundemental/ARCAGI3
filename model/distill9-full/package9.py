"""Package a portable, read-only evidence snapshot; never include auth or loose environment files."""
import os
import hashlib
import json
import re
import zipfile
from pathlib import Path
from common9 import HOME, OUT, read_json, sha
from archive9 import digest

def main():
    os.umask(0o077)
    manual=next(f for f in HOME.glob("*.md") if "runs/levels.json" in f.read_text())
    top=set(HOME.glob("*.md"))|set(HOME.glob("*.py"))|{HOME/"env9.sh"}
    top.update(HOME/f for f in re.findall(r"\]\(([^)]+)\)",manual.read_text()))
    top.update(OUT.glob("*.json"))
    for part in ("api-archive","sft/final","sft/partial","eval","fixed"):
        top.update(p for p in (OUT/part).rglob("*") if p.is_file() and "batches" not in p.parts)
    weights=OUT/"train/cot"
    top.update(weights.glob("*.json"))
    for ep in ("epoch1","epoch2"):
        top.update((weights/ep/"dev").glob("*"))
    top.add(OUT/"qwen35-9b-full-cot-lora.zip")
    output=OUT/"arcagi3-9b-cot-experiment.zip"
    tmp=output.with_suffix(".part")
    hashes={}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for path in sorted(top):
            assert path.is_file() and path.resolve().is_relative_to(HOME)
            if path.name=="pilot-verified.json":continue
            rel=str(path.relative_to(HOME))
            assert not any(part.startswith(".") for part in Path(rel).parts)
            assert "secret" not in rel and not rel.endswith(".env")
            mode=zipfile.ZIP_STORED if path.suffix in (".zip",".gz") else zipfile.ZIP_DEFLATED
            z.write(path,rel,compress_type=mode)
            hashes[rel]=digest(path)
        z.writestr("SHA256SUMS", "".join(f"{h}  {n}\n" for n,h in hashes.items()))
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist())==len(hashes)+1
        for name,h in hashes.items():
            with z.open(name) as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h
    tmp.replace(output)
    print("Verified experiment bundle",len(hashes),output.stat().st_size,digest(output))

if __name__=="__main__":
    main()
