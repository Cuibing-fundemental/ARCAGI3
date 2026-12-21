"""Build a portable archive of the comparison, evidence and source files. Do not bundle weights."""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
FOUR=ROOT/"last-study"
ARCHIVE=OUT/"output/ARCAGI3-scale-materials.zip"


def files():
    targets=[OUT/s for s in (
        "review.html","viewer-template.html","scale.json","paired-levels.csv",
        "paths.json","paths.csv","output/pdf/ARCAGI3-scale.pdf","check_viewer.cjs",
        "check_comparison.py","build_slides.py","package.py")]
    for d,size in ((FOUR,4),(OUT,9)):
        targets.extend(d/s for s in ("check_results.py","summary.json","levels.csv","first-rules.csv",
                                     "frozen.json","paired-prompts.csv","divergences.csv"))
        targets.extend((d/"checked").rglob("*.json"))
        runs=ROOT/f"runs/last-rule{size}"
        targets.extend(p for p in runs.rglob("*.json") if not any(k.startswith("check-") for k in p.parts))
    targets.append(FOUR/"bfs.json")
    targets.append(ROOT/"sft-talk/build.py")
    targets.extend(OUT.glob("*.md"))
    targets.extend(ROOT.glob("last_*.py"))
    targets.extend(p for p in ROOT.glob("size9_*.py") if not p.name.startswith("size9_cross"))
    targets.extend((OUT/"tex").glob("*.tex"))
    targets.extend((OUT/"tex/figures").glob("*.png"))
    assert len(targets)==len(set(targets))
    for p in sorted(targets):
        assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT)
        assert p.suffix.lower() in {".json",".py",".csv",".tex",".png",".pdf",".html",".md",".cjs"}
        yield p,p.relative_to(ROOT).as_posix()


def build():
    subprocess.run([sys.executable,"-B",str(OUT/"check_comparison.py")],check=True)
    checks=[]
    tmp=ARCHIVE.with_suffix(".part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in files():
            raw=p.read_bytes()
            checks.append(hashlib.sha256(raw).hexdigest()+"  "+name)
            z.writestr(name,raw)
        z.writestr("SHA256SUMS","\n".join(checks)+"\n")
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(checks)+1
        for line in z.read("SHA256SUMS").decode().splitlines():
            signature,name=line.split("  ",1)
            assert signature==hashlib.sha256(z.read(name)).hexdigest()
    tmp.replace(ARCHIVE)
    print("Files",len(checks),"bytes",ARCHIVE.stat().st_size,"SHA256",hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())


if __name__=="__main__":
    build()
