"""Assemble the presentation, evidence and new source files without weights or caches."""
import hashlib
import sys
import subprocess
import zipfile
from pathlib import Path

OUT=Path(__file__).resolve().parent
PARENT=OUT.parent
ARCHIVE=OUT/"output/ARCAGI3-RL-materials.zip"


def files():
    targets=[OUT/s for s in (
        "review.html","viewer-template.html","summary.json","levels.csv","first-rules.csv","bfs.json",
        "frozen.json","paired-prompts.csv","divergences.csv",
        "output/pdf/ARCAGI3-RL.pdf","check-viewer.cjs","check_results.py","build_slides.py","package.py")]
    targets+=list(OUT.glob("*.md"))
    targets+=list(PARENT.glob("last_*.py"))
    targets+=list((OUT/"checked").rglob("*.json"))
    targets+=[p for p in (PARENT/"runs/last-rule4").rglob("*.json") if not any(part.startswith("check-") for part in p.parts)]
    targets+=list((OUT/"tex").glob("*.tex"))
    assembled="".join(p.read_text(encoding="utf-8") for p in targets if p.suffix==".tex")
    targets+=[p for p in (OUT/"tex/figures").glob("*.png") if "{"+p.stem+"}" in assembled]
    assert len(targets)==len(set(targets))
    for p in sorted(targets):
        assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(PARENT)
        yield p,p.relative_to(PARENT).as_posix()


def build():
    subprocess.run([sys.executable,"-B",str(OUT/"check_results.py")],check=True)
    checks=[]
    with zipfile.ZipFile(ARCHIVE,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in files():
            raw=p.read_bytes()
            checks.append(hashlib.sha256(raw).hexdigest()+"  "+name)
            z.writestr(name,raw)
        z.writestr("SHA256SUMS","\n".join(checks)+"\n")
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(checks)+1
        for line in z.read("SHA256SUMS").decode().splitlines():
            signature,name=line.split("  ",1)
            assert signature==hashlib.sha256(z.read(name)).hexdigest()
        print("Files",len(checks),"bytes",ARCHIVE.stat().st_size,"SHA256",hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())


if __name__=="__main__":
    build()
