"""Cross-check the rendered slides and assemble the self-contained source distribution."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
STEM = "ARCAGI3-SFT"
OUT = ROOT / "output"
TMP = ROOT / "tmp/pdfs"
archive = OUT / (STEM + "-LaTeX.zip")
read = lambda path: json.loads(path.read_text(encoding="utf-8"))


def make_training():
    results = read(ROOT.parent/"results/sft-results.json")
    source = read(EVIDENCE/"measures.json")
    subset = dict(sources=source["sources"], training=results["training"], motivation=source["motivation"],
                  example=source["rule"], scores={}, comparisons={})
    for tag, data in results["scores"].items():
        subset["scores"][tag] = dict(full=data["full"])
        for key in ("rules", "actions"):
            if key in data:
                subset["scores"][tag][key] = data[key]["all"]
    for tag, data in results["comparisons"].items():
        subset["comparisons"][tag] = data["full"]
    (EVIDENCE/"training.json").write_text(json.dumps(subset, indent=2)+"\n", encoding="utf-8")
    return subset


def check_pdf():
    pages = {}
    for name, n in [(STEM, 8), (STEM+"-notes", 2)]:
        log = (TMP/(name+".log")).read_text(encoding="utf-8",errors="replace")
        assert not re.search(r"Warning:|Overfull|Underfull|Missing character|^! ", log, re.M)
        raw = (TMP/(name+".txt")).read_text(encoding="utf-8")
        pages[name] = [re.sub(r"\s+", "", p) for p in raw.split("\f") if p.strip()]
        assert len(pages[name]) == n
        for i in range(1,n+1):
            assert (TMP/f"{name}-{i}.png").stat().st_size > 20000
    training = make_training()
    report = read(EVIDENCE / "windows357.json")["results"]
    main = pages[STEM]
    for pos, n in enumerate(("3", "5", "7"),4):
        slide = main[pos]
        assert n in slide and "177" in slide
        for size in ("4","9"):
            r = report[n][size]
            a, b = r["all"]["base"], r["all"]["sft"]
            before, after = (f"{100*z/177:.2f}%" for z in (a,b))
            assert f"{size}B{a}{b}" in slide
            assert f"{before}→{after}" in slide
            for src in ("official","custom"):
                assert f"{r[src]['base']}→{r[src]['sft']}" in slide
            assert "+"+str(b-a) in main[7]
            assert f"{size}B" in pages[STEM+"-notes"][1]
        for c in ("nearest","repeat"):
            assert str(report[n]["controls"][c]) in slide
    for phase in ("base","sft"):
        scores = training["scores"]["main4-"+phase]
        for val in [scores["rules"]["exact"],scores["actions"]["accuracy"]]:
            assert f"{val*100:.2f}%" in main[2]
        for metric in ("repeat","switch"):
            assert f"{scores['actions'][metric]*100:.2f}%" in main[7]
    for value in (6221,4013,2208,2886,3335,3602,267,1140,5863):
        assert f"{value:,}" in main[2]
    assert "5:00" in pages[STEM+"-notes"][1]
    print("PDF text verified against the recorded training and handoff results.")


def build():
    check_pdf()
    files=[ROOT/"README.md", OUT/(STEM+"-review.html")]
    files.extend(OUT/"pdf"/(STEM+suffix+".pdf") for suffix in ("","-notes"))
    files.extend(EVIDENCE/name for name in ("windows357.json","windows357.csv","training.json","check.py"))
    files.extend(ROOT/"tex"/(name+".tex") for name in (STEM,STEM+"-notes","style","slides-layout","comparison","opening","results"))
    figures=["ls20-official-l06-start"]+[f"ls20-{v}-04-start" for v in "abc"]
    figures += ["ls20-c-04-tail"+str(n) for n in (3,5,7)]
    files.extend(ROOT/"tex/figures"/(name+".png") for name in figures)
    assert len(set(files)) == len(files) and all(p.is_file() for p in files)
    with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:
            z.write(p,p.relative_to(ROOT).as_posix())
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=TMP) as test:
        assert z.testzip() is None
        for p in files:
            assert z.read(p.relative_to(ROOT).as_posix()) == p.read_bytes()
        z.extractall(test)
        subprocess.run([sys.executable,"-X","utf8",str(Path(test)/"evidence/check.py")],check=True)
        doc=(Path(test)/"README.md").read_text(encoding="utf-8")
        assert all((Path(test)/link).exists() for link in re.findall(r"\]\(([^)]+)\)",doc))
    print("Checked all", len(files),"files and successfully tested the extracted bundle.", archive.stat().st_size)


if __name__=="__main__":
    build()
