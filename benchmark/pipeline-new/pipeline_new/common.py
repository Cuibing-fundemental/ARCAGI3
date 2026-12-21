from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "arcengine"))


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_inventory():
    packages = ["numpy", "pydantic", "fastapi", "jsonschema", "deepseek-harness-sdk", "deepseek-harness-runtime-bin"]
    return {"python": sys.version, "executable": sys.executable, "validation_contract": "search-actions/v1",
            "packages": {name: importlib.metadata.version(name) for name in packages},
            "uv_lock_sha256": file_hash(ROOT / "uv.lock"),
            "game_base_sha256": file_hash(ROOT / "pipeline_new" / "game_base.py"),
            "actions_sha256": file_hash(ROOT / "pipeline_new" / "actions.py"),
            "search_sha256": file_hash(ROOT / "pipeline_new" / "search.py"),
            "adapter_base_sha256": file_hash(ROOT / "pipeline_new" / "adapter_base.py"),
            "logical_maps_sha256": file_hash(ROOT / "pipeline_new" / "logical_maps.py"),
            "reference_contract_sha256": file_hash(ROOT / "pipeline_new" / "reference_contract.py"),
            "course_visual_sha256": file_hash(ROOT / "pipeline_new" / "course_visual.py"),
            "rendering_sha256": file_hash(ROOT / "pipeline_new" / "rendering.py")}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def confined(root: Path, name: str, *, existing=False) -> Path:
    if not name or Path(name).is_absolute() or "\\" in name or ".." in Path(name).parts:
        raise ValueError("A relative POSIX path is required")
    root = root.resolve()
    path = (root / name).resolve(strict=existing)
    path.relative_to(root)
    if path == root:
        raise ValueError("A file path is required")
    return path


def load_module(path: Path, prefix="generated"):
    name = prefix + "_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scrub_environment() -> dict[str, str]:
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    return env
