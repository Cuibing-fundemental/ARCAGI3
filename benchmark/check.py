"""Validate the export by loading and resetting every registered game."""
import argparse
from pathlib import Path
import sys
import hashlib
import traceback

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", nargs="?", type=Path, default=Path(__file__).resolve().parent / "data")
data = parser.parse_args().data.resolve()
for line in (data / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {name}")

sys.path.insert(0, str(data / "runtime"))
from pipeline_new.common import load_module, read_json
from arcengine import ActionInput, GameAction

seen = set()
failed = []
for section in ("official", "custom"):
    entries = sorted((data / section).glob("*/*/metadata.json"))
    if not entries:
        raise ValueError(f"Missing {section} games")
    for meta in entries:
        info = read_json(meta)
        game = meta.parents[1].name
        try:
            mod = load_module(meta.with_name(game + ".py"))
            cls = getattr(mod, info.get("class_name", game.capitalize()))
            engine = cls()
            first = engine.perform_action(ActionInput(id=GameAction.RESET), raw=True)
            assert len(first.frame[-1]) == 64 and all(len(row) == 64 for row in first.frame[-1])
            assert info["game_id"] not in seen
            seen.add(info["game_id"])
        except Exception:
            traceback.print_exc()
            failed.append(info["game_id"])
    print(section, len(entries))
if failed:
    raise SystemExit(f"Failed resets: {failed}")
print("Verified games:", len(seen))
