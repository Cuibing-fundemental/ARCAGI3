"""Extract two native R11L object families for a new court layout."""
from pathlib import Path

from pipeline_new.common import ROOT, file_hash, load_module, write_json

source = ROOT.parent / "Kaggle-Starter/environment_files/official/r11l/495a7899/r11l.py"
sprites = load_module(source).sprites
families = {}
for name in ("pumlzd", "orrqlj"):
    family = {}
    for role, prefix in (("body", "roefwu"), ("handle", "roefwulewcui"), ("dock", "flkdtg")):
        sprite = sprites[f"{prefix}-{name}"]
        family[role] = {"name": sprite.name, "pixels": sprite.pixels.tolist(), "layer": sprite.layer}
    families[name] = family
write_json(Path(__file__).with_name("role_motifs.json"), {"source_sha256": file_hash(source), "families": families})
