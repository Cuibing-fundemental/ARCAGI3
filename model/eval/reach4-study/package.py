"""Create an offline evidence bundle. No model files or original project dataset archives."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import zipfile

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
TARGET=OUT/"output/ARCAGI3-handoff-4B-materials.zip"


def files():
    direct=("review.html","viewer-template.html","results.json","levels.csv","attempts.csv","windows.csv","wins.csv",
       "sensitivity.py","sensitivity.json","contributions.csv","families.csv",
       "early-sensitivity.json","early-contributions.csv","early-families.csv","diagnostics.json","lineage.csv","feedback.csv","feedback.json","first10.json","first10.csv","order.json","order.csv","paths.json","paths.csv","archive.json","check_results.py","check_viewer.cjs","package.py","build_slides.py","report_values.py","budget.py","budget.csv",
       "output/pdf/ARCAGI3-handoff-4B.pdf")
    names=[OUT/name for name in direct]
    if (OUT/"swap.json").is_file():names.extend([OUT/"swap.csv",OUT/"swap.json"])
    if (OUT/"streams.json").is_file():names.extend([OUT/"streams.csv",OUT/"streams.json"])
    names.extend(OUT.glob("*.md"))
    names.extend((OUT/"first").glob("*.csv"))
    names.extend((OUT/"checked").glob("*.json"))
    names.extend((OUT/"tex").glob("*.tex"))
    names.extend((OUT/"tex/figures").glob("*.png"))
    names.extend(ROOT.glob("reach4_*.py"))
    names.append(ROOT/"sft-talk/build.py")
    config=json.loads((OUT/"results.json").read_bytes())
    for stage in config["stages"]:
        directory=ROOT/"runs/reach4"/stage/"test" if stage!="repeat" else ROOT/"artifacts/reach4-study/repeat-ascending"
        names.extend([directory/"protocol.json",directory/"summary.json"])
    for arm in ("tuned","rl","bonus","credit","seedb","seedc"):
        folder=ROOT/"runs/reach4/training"/arm
        if arm in ("seedb","seedc"):
            if arm not in config["stages"]:continue
            names.append(folder/"stream.json")
        if arm in ("bonus","credit"):
            if not (OUT/f"checked/{arm}-training.json").is_file():continue
            names.append(folder/"reward.json")
        names.extend([folder/x for x in ("selection.json","protocol.json","log.json")])
        names.extend(folder.glob("*/development.json"))
    assert len(names)==len(set(names)) and len(names)>40
    for file in sorted(names):
        assert file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(ROOT)
        assert file.suffix in {".json",".py",".csv",".tex",".md",".html",".cjs",".png",".pdf"}
        yield file,file.relative_to(ROOT).as_posix()


def build():
    subprocess.run([sys.executable,"-I","-B",str(OUT/"check_results.py")],check=True)
    hashes=[]
    temp=TARGET.with_suffix(".part")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as dest:
        for file,name in files():
            raw=file.read_bytes()
            hashes.append(hashlib.sha256(raw).hexdigest()+"  "+name)
            dest.writestr(name,raw)
        dest.writestr("SHA256SUMS","\n".join(hashes)+"\n")
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(hashes)+1==len(z.namelist())
        for line in z.read("SHA256SUMS").decode().splitlines():
            value,name=line.split("  ",1)
            assert hashlib.sha256(z.read(name)).hexdigest()==value
    temp.replace(TARGET)
    print("Created",TARGET.name,"entries",len(hashes),"bytes",TARGET.stat().st_size,
          "SHA256",hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__=="__main__":build()
