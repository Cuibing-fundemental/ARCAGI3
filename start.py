# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modelscope-hub==0.7.3", "numpy>=2,<3", "pydantic>=2.12,<3"]
# ///
"""Download the ARCAGI3 release and run the CPU baseline, or prepare GPU assets."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from modelscope_hub import HubApi

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark/data"
MANIFEST = "ceee40dea154e5421c8d48c88e8f549414203925534e8f44886db56f5f5d17e0"
ADAPTERS = {
    "sft": ("1ed5d99bb6fcfa1e7f95aa51d5fbd263a5dc2531a04c77a31049f6c885dc3f1d",
            "674b6067408419bfe98c35bbbb0c849fcb5b9e8c17bfab70f1d10deb89ea0c10"),
    "rl": ("77cb8af325623a4023f204f96a86b79f3348d3eb00be1dd09e155798ea7d31be",
           "ca2cd7b3a4594d597547b779873f5a9d6cbd27d291c3079f9d662bf31dd1aeff"),
}


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def prepare_data():
    manifest = DATA / "SHA256SUMS"
    if not manifest.exists() or (
        matches(manifest, MANIFEST)
        and any(not (DATA / line.split("  ", 1)[1]).is_file()
                for line in manifest.read_text().splitlines())
    ):
        HubApi().download_repo("AstronomerCuibing/ARCAGI3", "dataset",
                               local_dir=DATA, max_workers=12)
    if not matches(manifest, MANIFEST):
        raise SystemExit("Unexpected dataset manifest. Check benchmark/data before running.")
    run("benchmark/check.py")
    run("model/run.py", "prepare")


def download_models():
    api = HubApi()
    models = Path(os.environ.get("ARC_MODELS", ROOT / "models"))
    adapters = Path(os.environ.get("ARC_ADAPTERS", ROOT / "adapters"))
    for stage, hashes in ADAPTERS.items():
        repo = f"AstronomerCuibing/ARCAGI3-Qwen3.5-4B-{stage.upper()}-LoRA"
        for name, digest in zip(("adapter_config.json", "adapter_model.safetensors"), hashes):
            path = adapters / stage / name
            if not matches(path, digest):
                api.download_file(repo, "model", name, local_dir=path.parent,
                                  expected_sha256=digest)
            if not matches(path, digest):
                raise SystemExit(f"Unexpected adapter file: {path}")
        print(f"Verified {repo}", flush=True)
    api.download_repo("Qwen/Qwen3.5-4B", "model", local_dir=models / "Qwen3.5-4B")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("baseline", "prepare", "models"),
                        nargs="?", default="baseline")
    task = parser.parse_args().task
    if task == "models":
        download_models()
    else:
        prepare_data()
        if task == "baseline":
            run("model/run.py", "test")
            run("model/run.py", "reach4_jump.py", "repeat", "--split", "dev")
            print("Results: model/work/pass-study/runs/reach4/jump/repeat/dev/summary.json")
