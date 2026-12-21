"""Export the offline registry with its rendering and verification dependencies."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
PIPE = HERE / "pipeline-new"
RESOURCES = ("visual-sets", "visual-courses", "visual-pilots", "click-courses")


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def portable(path):
    text = path.read_text()
    if "pipeline-new" in text:
        # The SDK can execute the source without a module filename.
        var = "PIPELINE" if "if str(PIPELINE)" in text else "pipeline"
        start = text.index("from arcengine import ARCBaseGame") + len("from arcengine import ARCBaseGame")
        text = text[:start] + f'''

import os
if "__file__" in globals():
    data = Path(__file__).resolve().parents[3]
else:
    project = Path(sys.modules["__main__"].__file__).resolve().parent.parent
    data = Path(os.environ.get("ARC_DATA", project / "environment_files"))
{var} = data / "runtime"
''' + text[text.index("if str(" + var + ")"):]
        text = text.replace(".local/", "resources/").replace('".local"', '"resources"')
    elif path.parent.name in ("unit1", "unit2", "unit3"):
        text = re.sub(r'^project = .*\nroot = (.*)$',
                      r'if "__file__" in globals():\n    root = Path(__file__).resolve().parent\nelse:\n    project = Path(sys.modules["__main__"].__file__).resolve().parent.parent\n    root = \1',
                      text, flags=re.M)
    elif path.name == "tr87.py":
        text = text.replace("root = Path(sys.modules['__main__'].__file__).resolve().parent.parent", "root = Path(sys.modules['__main__'].__file__).resolve().parent.parent if '__file__' not in globals() else None")
        text = text.replace("        path = root / 'environment_files'", "        path = Path(__file__).with_name(name + '.py') if '__file__' in globals() else root / 'environment_files'")
    elif path.parent.name == "remake":
        text = text.replace('    project = Path(sys.modules["__main__"].__file__).resolve().parent.parent\n    rules_path = project / "environment_files/custom/ls20/remake/ls20_rules.py"',
                            '    if "__file__" in globals():\n        rules_path = Path(__file__).with_name("ls20_rules.py")\n    else:\n        project = Path(sys.modules["__main__"].__file__).resolve().parent.parent\n        rules_path = project / "environment_files/custom/ls20/remake/ls20_rules.py"')
    else:
        return
    path.write_text(text)


def manifest(dst):
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p != dst / "SHA256SUMS"
                   and "__pycache__" not in p.parts)
    with (dst / "SHA256SUMS").open("w") as out:
        for p in files:
            print(hashlib.sha256(p.read_bytes()).hexdigest(), "  ", p.relative_to(dst), sep="", file=out)
    print("Files:", len(files))


def export(registry, pipeline, annotations, dst):
    dst.mkdir(parents=True, exist_ok=False)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".env", "*.log")
    for section in ("official", "custom"):
        shutil.copytree(registry / section, dst / section, ignore=skip)
        print(section, len(list((dst / section).glob("*/*/metadata.json"))))
    for meta in (dst / "custom").glob("*/*/metadata.json"):
        portable(meta.with_name(meta.parents[1].name + ".py"))
    for folder in ("pipeline_new", "vendor"):
        shutil.copytree(PIPE / folder, dst / "runtime" / folder, ignore=skip)
    for name in RESOURCES:
        root = pipeline / ".local" / name
        for path in root.rglob("*"):
            rel = path.relative_to(root)
            if not path.is_file() or set(rel.parts) & {"checks", "workbench", "__pycache__"}:
                continue
            if name == "visual-sets":
                if path.suffix != ".json":
                    continue
            elif len(rel.parts) < 3 or rel.parts[1] not in ("stage1", "stage2", "stage3", "stage4", "stage5"):
                continue
            elif path.name in ("provenance.json", "check_result.json") or (
                    path.suffix not in (".py", ".json", ".bin") and not path.name.startswith("LICENSE")):
                continue
            copy(path, dst / "runtime/resources" / name / rel)
    for file in ("official_paths.json", "official_anchors.json"):
        copy(annotations / "rule-evaluation" / file, dst / "annotations" / file)
    for file in ("knowledge.json", "sources.json"):
        copy(annotations / "rule-sft" / file, dst / "annotations" / file)
    copy(HERE / "DATASET.md", dst / "README.md")
    for file in (annotations / "rule-sft/cache").glob("*.npz"):
        copy(file, dst / "annotations/cache" / file.name)
    manifest(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.registry, args.pipeline, args.annotations, args.output)
