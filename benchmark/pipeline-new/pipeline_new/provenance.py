"""Record content-addressed origins for bundled, licensed source components."""
from .common import ROOT, digest, file_hash, write_json


def main():
    engine = ROOT / "vendor" / "arcengine"
    inventory = {path.relative_to(engine).as_posix(): file_hash(path)
                 for path in engine.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    write_json(ROOT / "vendor" / "PROVENANCE.json", {
        "component": "ARCEngine source snapshot", "license": "MIT",
        "origin": "Local licensed LS20 player engine snapshot; preserved without gameplay changes",
        "tree_sha256": digest(inventory), "files": inventory,
        "note": "Content hashes identify this snapshot; no upstream release version is inferred."})
    source = ROOT / "examples" / "ls20"
    write_json(source / "PROVENANCE.json", {"game_id": "ls20-9607627b", "license": "MIT",
        "files": {path.relative_to(source).as_posix(): file_hash(path)
                  for path in source.rglob("*") if path.is_file() and path.name != "PROVENANCE.json" and "__pycache__" not in path.parts},
        "scope": "Original source and embedded maps only; no generated Domain, curriculum, or answers"})
    print("Bundled source provenance recorded")


if __name__ == "__main__":
    main()
