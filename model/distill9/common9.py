"""Runtime settings for the 9B suffix experiment."""
import os
import sys
from pathlib import Path
from hashlib import sha256

HOME = Path(__file__).resolve().parent
STUDY = Path(os.getenv("ARC_STUDY", HOME.parent / "work/pass-study")).resolve()
OUT = HOME / "runs"
sys.path.insert(0, str(STUDY))
from world import DS, LEVELS, keys, save, read_json

SEED = 4711
SUFFIX = 20
MAIN = STUDY / "runs/main9"
HASHES = {"manifest": "948cddfcd670d886da41098271b559ab3e6393f12d8f89440cdc10cd78784cb3",
          "labels_train": "6332bf13af3b7750ad6ada38fadf75fc4fac390cf820a8e44c60cec146147b00",
          "actions_train": "e28cc109d0c86bcaca66e2e990f031024072ff8c94cdf0cbccdab27938698bf7"}

def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def check():
    assert [len(keys(s)) for s in ("train", "dev", "test")] == [234, 42, 177]
    assert len(set.union(*(set(keys(s)) for s in ("train", "dev", "test")))) == 453
    assert all(sha(DS / (name + ".json")) == value for name, value in HASHES.items())

def initial():
    epoch = read_json(MAIN / "selection.json")["epoch"]
    folder = MAIN / f"epoch{epoch}"
    assert epoch == 2 and sha(folder / "adapter_model.safetensors") == "76a91b3044200f246a6302c74f31b0bb25b7ffb0d4608d97fb1796a69f657de2"
    return folder

def student(path=None, train=False):
    from network import Policy
    from reach4_infer import model_config
    args = model_config()
    args.size = "9B"
    args.inference = 16
    p = Policy(args)
    if path is not None:
        p.adapt(path, train=train)
    assert p.size == 32
    p.model.eval()
    return p

def provenance():
    return {f.name: sha(f) for f in [*(STUDY / (name + ".py") for name in
        ("reach4_history","reach4_jump","reach4_infer","reach4_metric","reach4_core",
         "world","perception","network","last_reward","last_history","reach4_packing")),
         HOME/"common9.py", HOME/"evaluate9.py"]}

def write_once(path, data):
    if path.exists():
        if read_json(path) != data:
            raise RuntimeError(f"Protocol mismatch: {path}")
    else:
        save(path, data)
