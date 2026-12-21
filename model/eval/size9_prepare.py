"""Materialize a 9B replica from the pinned 4B study without editing its inputs."""
import hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
START="76a91b3044200f246a6302c74f31b0bb25b7ffb0d4608d97fb1796a69f657de2"
OLD="e54b32f800d67523b9f188dec3a24940703894e887718f61343fda41ea580da7"
PINS={
    "plan":"25c5c6329ce48343a37fae1b8da34e045116c4d2ccb53bbc7a32a7e54ff2753b",
    "rl":"de50f91ffbef0b1010884e4160d373ced37e72d20df99ca7faf589fbef6a3027",
    "run":"4ee867fed9ab2e3c4d3b5db8973c8f4b0c34eea66202bf59712286c15c5bb053",
    "flip":"95c17609fb3aab8d2b2e35ea52d9666229af3f305a5cb734ec8850839b4fc321",
}
CHANGES={
    "plan":[(OLD,START),("runs/main4/epoch3","runs/main9/epoch2"),
            ('"runs/main4/selection.json")["epoch"] == 3','"runs/main9/selection.json")["epoch"] == 2')],
    "rl":[("from last_plan import","from size9_plan import"),('"last_plan.py"','"size9_plan.py"'),
          ('"last_rl.py"','"size9_rl.py"'),("10469376","13860864"),('args.size=="4B"','args.size=="9B"'),
          ('batch=3,inference=32,out="runs/last-rule4"','size="9B",batch=2,inference=48,out="runs/last-rule9"')],
    "run":[("runs/last-rule4","runs/last-rule9"),('"last_rl.py"','"size9_rl.py"'),('"--batch","3"','"--batch","2"')],
    "flip":[("from last_plan import","from size9_plan import"),("runs/last-rule4","runs/last-rule9"),
            ('args.size=="4B"','args.size=="9B"')],
}


def make(source,dest,checksum,changes):
    raw=source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==checksum,source
    code=raw.decode()
    for before,after in changes:
        assert before in code,before
        code=code.replace(before,after)
    compile(code,str(dest),"exec")
    if dest.exists():
        assert dest.read_bytes()==code.encode(),f"Existing replica differs: {dest.name}"
    else:
        dest.write_bytes(code.encode())
    print(dest.name,hashlib.sha256(code.encode()).hexdigest())


if __name__=="__main__":
    for module,pin in PINS.items():
        make(HERE/f"last_{module}.py",HERE/f"size9_{module}.py",pin,CHANGES[module])
