"""Check what PIPELINE_CONTEXT inputs are available."""
import json
from pathlib import Path

# PIPELINE_CONTEXT is provided by the runtime
print("PIPELINE_CONTEXT keys:", list(PIPELINE_CONTEXT.keys()))
print("Inputs:", PIPELINE_CONTEXT.get("inputs", {}))
for k, v in PIPELINE_CONTEXT.get("inputs", {}).items():
    p = Path(v)
    if p.exists():
        files = list(p.iterdir())
        print(f"  Input {k}: {v} files: {[f.name for f in files[:20]]}")
    else:
        print(f"  Input {k}: {v} (does not exist)")