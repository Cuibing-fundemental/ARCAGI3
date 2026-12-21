from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from .common import ROOT, digest, file_hash, read_json, runtime_inventory, scrub_environment, write_json
from .models import Budget, RuleFile
from .processes import child_options, run_helper, terminate_tree
from .secrets import Credentials
from .store import Store, new_id, now

TERMINAL = {"complete", "failed", "cancelled", "interrupted"}


def snapshot_files(source: Path, data_root: Path):
    ignored = {".git", ".venv", "node_modules", "__pycache__", ".local", ".env"}
    for parent, directories, files in os.walk(source, followlinks=False):
        base = Path(parent)
        retained = []
        for name in directories:
            if name in ignored:
                continue
            path = base / name
            if path.is_symlink():
                raise ValueError("Source snapshots cannot contain symbolic links")
            if not path.resolve().is_relative_to(data_root):
                retained.append(name)
        directories[:] = retained
        for name in files:
            if name in ignored:
                continue
            path = base / name
            if not path.resolve().is_relative_to(data_root):
                yield path


class Manager:
    def __init__(self, store: Store):
        self.store = store
        self.processes = {}
        self.streams = {}
        self.lock = threading.RLock()
        self.closed = False
        # Recovery preserves the durable budget; nothing interrupted is completed.
        for project in store.projects():
            for task in store.tasks(project["id"]):
                if task["status"] in {"running", "queued", "cancelling"}:
                    store.update_task(task["id"], status="interrupted", error="Service restarted; resume or retry explicitly")
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def create_project(self, name, game_id, source_path, *, reference_preview=False):
        source = Path(source_path).expanduser().resolve(strict=True)
        if not source.is_dir():
            raise ValueError("Select a source directory containing game scripts and map files")
        project_id = new_id()
        root = self.store.root / "projects" / project_id
        target = root / "source"
        target.mkdir(parents=True)
        inventory = []
        total = 0
        try:
            for path in snapshot_files(source, self.store.root):
                if path.is_symlink():
                    raise ValueError("Source snapshots cannot contain symbolic links")
                if not path.is_file():
                    continue
                if path.name.startswith(".env") or "credential" in path.name.lower() or path.suffix.lower() in {".key", ".pem"}:
                    continue
                size = path.stat().st_size
                total += size
                if size > 20_000_000 or total > 100_000_000 or len(inventory) >= 1000:
                    raise ValueError("Source snapshot exceeds the file count or size limit")
                rel = path.relative_to(source)
                destination = target / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                inventory.append({"path": rel.as_posix(), "sha256": file_hash(destination), "bytes": size})
            if not any(row["path"].endswith(".py") for row in inventory):
                raise ValueError("Source snapshot needs at least one Python game script")
            for path in target.rglob("*"):
                if path.is_file():
                    path.chmod(0o444)
            data = {"id": project_id, "contract_version": 6, "reference_preview": reference_preview, "name": name.strip() or game_id, "game_id": game_id,
                    "source_root": str(target), "source_manifest": sorted(inventory, key=lambda row: row["path"]),
                    "created_at": now(), "original_source_path": str(source)}
            data["source_digest"] = digest(data["source_manifest"])
            write_json(root / "project.json", data)
            self.store.save_project(data)
            return data
        except Exception:
            # Retain failed input preparation for diagnosis; no project is published.
            raise

    def _check_idle(self, project_id, exclude=None):
        if any(task["status"] in {"running", "queued", "cancelling"} and task["id"] != exclude
               for task in self.store.tasks(project_id)):
            raise ValueError("This project already has an active task")

    def _check_logic_ready(self, project_id, stage):
        inputs = self.store.input_directories(project_id, stage)
        if stage > 1:
            from .validation import supported_rules
            rules = {}
            for name in ("core_rules.json", "additional_rules.json"):
                package = RuleFile.model_validate(read_json(Path(inputs["1"]) / name))
                rules.update({rule.id: rule for rule in package.rules})
            supported_rules(rules)

    def start(self, project_id, stage, profiles, budget, continuous=False, review_feedback=""):
        with self.lock:
            self.store.project(project_id)
            self._check_idle(project_id)
            self._check_logic_ready(project_id, stage)
            if review_feedback and (stage > 5 or continuous):
                raise ValueError("Review feedback is supported for one agent stage at a time")
            budget = Budget.model_validate(budget).model_dump()
            credentials = Credentials(self.store.root)
            for number in range(stage, 8 if continuous else stage + 1):
                if number <= 5:
                    credentials.get(profiles.get(str(number), ""))
            task = {"id": new_id(), "project_id": project_id, "stage": stage, "start_stage": stage,
                    "status": "queued", "profiles": profiles, "budget": budget, "continuous": continuous,
                    "usage": {}, "attempts": [], "created_at": now(), "error": None,
                    "review_feedback": review_feedback}
            self.store.save_task(task)
            self._spawn(task)
            return self.store.task(task["id"])

    def _spawn(self, task):
        root = self.store.root / "tasks" / task["id"]
        root.mkdir(parents=True, exist_ok=True)
        stream = (root / "worker.log").open("a", encoding="utf-8")
        self.store.update_task(task["id"], status="running", error=None)
        try:
            process = subprocess.Popen([sys.executable, "-B", "-m", "pipeline_new.worker", str(self.store.root), task["id"]],
                                       cwd=ROOT, env=scrub_environment(), stdout=stream,
                                       stderr=subprocess.STDOUT, **child_options())
        except Exception:
            stream.close()
            self.store.update_task(task["id"], status="failed", error="Could not launch task worker")
            raise
        self.processes[task["id"]] = process
        self.streams[task["id"]] = stream
        self.store.event(task["id"], "task_started", stage=task["stage"])

    def resume(self, task_id, budget=None):
        with self.lock:
            task = self.store.task(task_id)
            if task["status"] not in {"failed", "cancelled", "interrupted"}:
                raise ValueError("Only interrupted, cancelled, or failed tasks can be resumed")
            self._check_idle(task["project_id"], exclude=task_id)
            self._check_logic_ready(task["project_id"], task["stage"])
            if budget is not None:
                task["budget"] = Budget.model_validate(budget).model_dump()
            task["status"] = "queued"
            self.store.save_task(task)
            self._spawn(task)
            return self.store.task(task_id)

    def cancel(self, task_id):
        with self.lock:
            task = self.store.task(task_id)
            if task["status"] in TERMINAL:
                return task
            self.store.update_task(task_id, status="cancelling")
            process = self.processes.get(task_id)
            if process:
                terminate_tree(process)
            self.store.update_task(task_id, status="cancelled", error="Cancelled by user")
            self.store.event(task_id, "task_cancelled", stage=task["stage"])
            return self.store.task(task_id)

    def _monitor(self):
        while not self.closed:
            with self.lock:
                for task_id, process in list(self.processes.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    self.processes.pop(task_id)
                    self.streams.pop(task_id).close()
                    task = self.store.task(task_id)
                    if task["status"] in {"running", "queued"}:
                        self.store.update_task(task_id, status="failed", error=f"Worker exited unexpectedly ({code})")
                        self.store.event(task_id, "task_failed", error="Worker exited unexpectedly")
            time.sleep(0.2)

    def close(self):
        self.closed = True
        with self.lock:
            for task_id, process in self.processes.items():
                terminate_tree(process)
                if self.store.task(task_id)["status"] not in TERMINAL:
                    self.store.update_task(task_id, status="interrupted", error="Service stopped; resume explicitly")
            for stream in self.streams.values():
                stream.close()
        self.monitor.join(timeout=2)

    def revise(self, project_id, stage, name, content):
        from .common import confined
        with self.lock:
            self._check_idle(project_id)
            editable = {1: {"core_rules.json", "additional_rules.json", "maps.json"},
                        2: {"map_protocol.json", "example_maps.json", "rule_cases.json"},
                        4: {"curriculum.json"}, 5: {"campaigns.json"}}
            if stage not in editable:
                raise ValueError("Manual revision supports rule, map, curriculum, and campaign JSON only")
            heads = self.store.heads(project_id)
            head = heads.get(str(stage))
            if not head:
                raise ValueError("No published stage to revise")
            if name not in editable[stage]:
                raise ValueError("This artifact cannot be manually edited")
            if name not in head["hashes"]:
                raise ValueError("Artifact not present in this stage")
            if Credentials(self.store.root).redact(content) != content:
                raise ValueError("Artifact contains a configured credential")
            value = json.loads(content)
            directory = self.store.root / "revisions" / new_id()
            shutil.copytree(head["directory"], directory / "work")
            write_json(confined(directory / "work", name), value)
            project = self.store.project(project_id)
            ctx = make_context(self.store, project, stage, directory / "work", Budget().model_dump(), source_access=False)
            if stage == 1 and ctx["require_course_visual"]:
                ctx["published_probe_hashes"] = head["hashes"]
            context = directory / "context.json"; write_json(context, ctx)
            run_helper("validate", context)
            write_json(directory / "work" / "check_result.json", read_json(context.with_suffix(".result.json")))
            write_json(directory / "work" / "provenance.json", {
                "source_digest": ctx["source_digest"], "engine_digest": ctx["engine_digest"],
                "runtime": ctx["runtime"], "stage": stage, "origin": "manual_revision", "parent_hashes": head["hashes"]})
            self.store.publish(project_id, stage, directory / "work", head["task_id"], origin="manual_revision")
            return self.store.heads(project_id)


def make_context(store, project, stage, work, budget, *, source_access=True):
    source_context = {}
    if stage == 1 and source_access:
        for item in project["source_manifest"]:
            if file_hash(Path(project["source_root"]) / item["path"]) != item["sha256"]:
                raise ValueError("Source snapshot hash changed")
        source_context = {"source_root": project["source_root"], "source_manifest": project["source_manifest"]}
    engine = ROOT / "vendor" / "arcengine"
    return {"stage": stage, "game_id": project["game_id"], "require_traced_game": project.get("contract_version", 1) >= 2,
            "require_visual_assets": project.get("contract_version", 1) >= 3,
            "require_reference_contract": project.get("contract_version", 1) >= 4,
            "require_search_actions": project.get("contract_version", 1) >= 5,
            "require_course_visual": project.get("contract_version", 1) >= 6 and not project.get("reference_preview"),
            "legacy_asset_palette": project.get("contract_version", 1) < 6,
            "reference_preview": project.get("reference_preview", False), **source_context,
            "source_digest": project.get("source_digest", digest(project["source_manifest"])),
            "inputs": store.input_directories(project["id"], stage),
            "input_hashes": {key: value["hashes"] for key, value in store.heads(project["id"]).items() if int(key) < stage},
            "runtime": runtime_inventory(),
            "work": str(work), "budget": budget, "engine_digest": digest({p.relative_to(engine).as_posix(): file_hash(p)
                for p in engine.rglob("*.py")})}
