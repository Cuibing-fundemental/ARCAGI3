"""Snapshot only pinned engines, games and demonstration files."""
from pathlib import Path
import hashlib, json, zipfile
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/"benchmark/data"

def pack():
    hashes = {}
    with zipfile.ZipFile(HERE/"inputs.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        def put(path, name):
            data = path.read_bytes()
            name = "inputs/"+str(name)
            assert name not in hashes
            hashes[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(name,data)
        pipe = DATA/"runtime"
        for pattern in ["pipeline_new/*.py","vendor/arcengine/**/*.py","vendor/arcengine/LICENSE*"]:
            for f in sorted(pipe.glob(pattern)):
                put(f,f.relative_to(pipe))
        env = DATA
        for f in sorted((env/"official").glob("*/*/*.py")):
            put(f,"official/"+f.name)
        for f in sorted((env/"custom").glob("*/seta/*.py")):
            g=f.stem
            origin = next(d/g for d in (pipe/"resources/visual-courses", pipe/"resources/visual-pilots")
                          if (d/g/"stage5/course.json").is_file())
            for p in ["stage2/game.py","stage3/adapter.py","stage3/visual_assets.json"]:
                if (origin/p).is_file():
                    put(origin/p, f"custom/{g}/"+Path(p).name)
            for v in "abc":
                put(pipe/"resources/visual-sets"/g/f"playable-{v}.json",f"custom/{g}/{v}.json")
        for p in ("official_paths.json","official_anchors.json"):
            put(DATA/"annotations"/p,p)
        for f in sorted((DATA/"annotations/cache").glob("*.npz")):
            put(f,"cache/"+f.name)
        for p in ("make_data.py","formatting.py"):
            put(ROOT/"model/train/rules"/p,p)
        archive.writestr("inputs/hashes.json",json.dumps(hashes,indent=2))
    print("Input files",len(hashes),"bytes",(HERE/"inputs.zip").stat().st_size)

if __name__=="__main__":
    pack()
