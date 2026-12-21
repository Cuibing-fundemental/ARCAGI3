"""Build and inspect the two XeLaTeX documents using a clean compilation directory."""
import argparse
from pathlib import Path
import tempfile
import subprocess
import json
import shutil
import os
import sys
import re

HOME=Path(__file__).resolve().parent
SOURCE=HOME/"tex"
PREVIEW=HOME/"tmp/pdfs"
OUTPUT=HOME/"output/pdf"

def build(name,plugin,scratch):
    PREVIEW.mkdir(parents=True,exist_ok=True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="arc-sft-",dir=scratch) as folder:
        work=Path(folder)
        source=shutil.copytree(SOURCE,work/"src")
        target=work/"out"
        target.mkdir()
        env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8",TEMP=str(work),TMP=str(work))
        args=[sys.executable,"-X","utf8","scripts/compile_latex.py",str(source/(name+".tex")),
              "--compiler","texlive","--engine","xelatex","--output-directory",str(target),"--json"]
        p=subprocess.run(args,cwd=plugin,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env)
        if p.stderr:print(p.stderr[-1500:])
        try:
            result=json.loads(p.stdout)
        except ValueError:
            print(p.stdout[-3000:]);raise
        log=target/(name+".log")
        if log.is_file():
            shutil.copyfile(log,PREVIEW/log.name)
            log_text=log.read_text(encoding="utf8",errors="replace")
            terms=["Overfull","Missing character","undefined references","Font Warning","multiply defined"]
            for x in log_text.splitlines():
                if any(w in x for w in terms):
                    print(x[:200])
        if p.returncode!=0 or not result["pdfExists"]:
            print(result["log"][-4200:])
            raise RuntimeError("LaTeX compilation failed")
        pdf=target/(name+".pdf")
        native=Path(shutil.which("pdftoppm")).parent
        def tool(n):
            local=native/(n+(".exe" if os.name=="nt" else ""))
            return str(local) if local.exists() else n
        info=subprocess.check_output([tool("pdfinfo"),str(pdf)],text=True,encoding="utf8",errors="replace",env=env)
        print(name,*(s for s in info.splitlines() if s.startswith(("Pages:","Page size:","File size:"))))
        subprocess.run([tool("pdftotext"),"-layout",str(pdf),str(target/(name+".txt"))],check=True,env=env)
        subprocess.run([tool("pdftoppm"),"-png","-scale-to","1440",str(pdf),str(target/name)],check=True,env=env)
        fonts=subprocess.check_output([tool("pdffonts"),str(pdf)],text=True,encoding="utf8",errors="replace",env=env)
        print(fonts[:1050])
        (PREVIEW/(name+"-fonts.txt")).write_text(fonts,encoding="utf8")
        shutil.copyfile(target/(name+".txt"),PREVIEW/(name+".txt"))
        for path in target.glob(name+"-*.png"):
            shutil.copyfile(path,PREVIEW/path.name)
        dest=OUTPUT if not name.startswith("probe") else PREVIEW
        shutil.copyfile(pdf,dest/pdf.name)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="+")
    p.add_argument("--plugin",type=Path,required=True)
    p.add_argument("--scratch",type=Path)
    cfg=p.parse_args()
    for name in cfg.names:
        assert re.fullmatch(r"[A-Za-z0-9-]+",name)
        build(name,cfg.plugin,cfg.scratch)
