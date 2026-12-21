"""Restricted pipeline artifact tools exposed to dsh subagents over MCP."""
from __future__ import annotations

import json
from pathlib import Path
import time

from .common import ROOT, canonical, confined, digest, read_json, write_json
from .processes import run_helper
from .secrets import Credentials
from .actions import ACTION_ENCODING, WIDE_ACTION_ENCODING, encoding_for, read_actions, write_actions
from .visual_assets import stage1_files, required_files

STAGE_NAMES = {1: "Extract rules and maps", 2: "Implement independent Domain",
               3: "Implement ARC adapter", 4: "Design learning curriculum", 5: "Generate A/B/C levels",
               6: "Root-replay BFS", 7: "Real ARC replay"}
REQUIRED_FILES = {1: ["core_rules.json", "additional_rules.json", "maps.json"],
                  2: ["game.py", "map_protocol.json", "example_maps.json", "rule_cases.json"],
                  3: ["adapter.py"], 4: ["curriculum.json"], 5: ["campaigns.json"]}
MAX_WRITE_CHARACTERS = 2_000_000


def tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or [], "additionalProperties": False}}}


TOOLS = [
    tool("capture_source", "Stage 1 only: independently capture all source ARC levels, raw parameters, initialized sprite instances and native frames. Select the source module and zero-argument factory. Writes source_snapshot.json; inspect concise inventories with run_python, never dump all pixels.",
         {"module": {"type": "string"}, "factory": {"type": "string"}}, ["module", "factory"]),
    tool("list_files", "List source, stage inputs, contract documentation, or current work files.",
         {"area": {"type": "string"}}, ["area"]),
    tool("read_file", "Read a UTF-8 file with one-based line numbers. Areas: source, contracts, templates, work, stage1..stage5.",
         {"area": {"type": "string"}, "path": {"type": "string"}, "start_line": {"type": "integer"}, "line_count": {"type": "integer"}}, ["area", "path"]),
    tool("write_file", "Write or append a UTF-8 artifact in the current stage work directory. Assemble large files in small chunks.",
         {"path": {"type": "string"}, "content": {"type": "string", "maxLength": MAX_WRITE_CHARACTERS},
          "mode": {"type": "string", "enum": ["replace", "append"]}}, ["path", "content"]),
    tool("replace_text", "Apply an exact text replacement to an existing work file. Prefer this for focused repairs to preserve working code. The match count must equal expected_count.",
         {"path": {"type": "string"}, "old": {"type": "string", "minLength": 1},
          "new": {"type": "string"}, "expected_count": {"type": "integer", "minimum": 1, "maximum": 1000}},
         ["path", "old", "new"]),
    tool("write_actions", "Write a .bin action path using an integer array of action IDs 1..7 and clicks encoded as 0x1000 | (y << 6) | x with x and y in 0..63. Legacy compact strings accept 1..6.",
         {"path": {"type": "string"}, "actions": {"anyOf": [
             {"type": "string", "pattern": "^[1-6]*$", "maxLength": 1_000_000},
             {"type": "array", "items": {"type": "integer"}, "maxItems": 1_000_000}]}}, ["path", "actions"]),
    tool("read_actions", "Decode a .bin action path. Legacy paths return compact digits 1..6; wide paths return an integer array including coordinates.",
         {"area": {"type": "string"}, "path": {"type": "string"}}, ["area", "path"]),
    tool("run_python", "Run an authored Python extraction/probe/test script with limits and no API credentials. WORK_ROOT and PIPELINE_CONTEXT are provided. Only stage 1 receives SOURCE_ROOT. Later stages use generated rules, games and logical maps. Write large results to work files, not stdout.",
         {"path": {"type": "string"}}, ["path"]),
    tool("check", "Run the fixed stage checks in a resource-limited, credential-free Python process. Read failures and repair artifacts.",
         {"scope": {"type": "string", "enum": ["current_stage"]}}, ["scope"]),
    tool("probe_search", "Stage 5 only: run bounded real BFS on current campaigns, including teaching-rule coverage. Writes search_results.json and binary paths into work. This is diagnostic, not publication of stage 6 or 7. Read failures and repair maps.",
         {"scope": {"type": "string", "enum": ["current_stage"]}}, ["scope"]),
    tool("finish", "Finish only after the latest stage checks have passed. Any subsequent write requires another check.",
         {"scope": {"type": "string", "enum": ["current_stage"]}}, ["scope"])]


def endpoint(base_url):
    return base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"


class ArtifactTools:
    def __init__(self, store, task_id, ctx, profile, cancelled):
        self.store, self.task_id, self.ctx, self.profile = store, task_id, ctx, profile
        self.stage, self.work = ctx["stage"], Path(ctx["work"])
        self.cancelled = cancelled
        self.budget = ctx["budget"]
        self.credentials = Credentials(store.root)
        self.checked_hash = None
        self.probe_round = 0
        self.areas = {"contracts": ROOT / "docs",
                      "templates": ROOT / "templates", "work": self.work}
        if self.stage == 1:
            self.areas["source"] = Path(ctx["source_root"])
        self.areas.update({"stage" + key: Path(value) for key, value in ctx["inputs"].items() if int(key) <= 5})
        if ctx.get("feedback_root"):
            self.areas["feedback"] = Path(ctx["feedback_root"])
        self.logs = self.work.parent / "agent"
        self.logs.mkdir(exist_ok=True)

    def event(self, kind, **data):
        clean = json.loads(self.credentials.redact(canonical(data)))
        self.store.event(self.task_id, kind, stage=self.stage, **clean)

    def usage(self):
        return self.store.task(self.task_id).get("usage", {}).get(str(self.stage), {"requests": 0, "tokens": 0, "seconds": 0})

    def save_usage(self, value):
        task = self.store.task(self.task_id)
        usage = task.get("usage", {}); usage[str(self.stage)] = value
        self.store.update_task(self.task_id, usage=usage)

    def artifact_digest(self):
        from .common import file_hash
        return digest({p.relative_to(self.work).as_posix(): file_hash(p) for p in self.work.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts})

    def execute_tool(self, name, args):
        if name == "capture_source":
            if self.stage != 1:
                raise ValueError("Source capture is available only in stage one")
            context = self.work.parent / "checks" / (str(time.time_ns()) + ".json")
            write_json(context, {**self.ctx, "capture_spec": args})
            self.checked_hash = None
            run_helper("capture", context, timeout=self.budget["check_seconds"],
                       memory_mb=self.budget["memory_mb"], cancelled=self.cancelled)
            return read_json(context.with_suffix(".result.json"))
        if self.stage >= 2 and name in {"list_files", "read_file", "read_actions"} and args.get("area") == "source":
            raise ValueError("Original source is available only in stage 1; later stages use generated artifacts")
        if self.stage >= 2 and name in {"read_file", "read_actions"} and args.get("area") == "stage1" and args.get("path") not in stage1_files(self.ctx):
            raise ValueError("Original maps are reference material only; use the stage2 map protocol and examples")
        if name == "replace_text":
            path = confined(self.work, args["path"], existing=True)
            old, new = args["old"], args["new"]
            expected = args.get("expected_count", 1)
            if not old or not isinstance(expected, int) or isinstance(expected, bool) or not 1 <= expected <= 1000:
                raise ValueError("Use nonempty old text and an expected_count between 1 and 1000")
            content = path.read_text(encoding="utf-8")
            count = content.count(old)
            if count != expected:
                raise ValueError(f"Exact replacement expected {expected} matches but found {count}; read the relevant lines first")
            result = self.execute_tool("write_file", {"path": args["path"], "content": content.replace(old, new)})
            return {**result, "replacements": count}
        if name == "run_python":
            path = confined(self.work, args["path"], existing=True)
            if path.suffix != ".py":
                raise ValueError("Select a Python script in the current stage work directory")
            context = self.work.parent / "checks" / (str(time.time_ns()) + ".json")
            write_json(context, {**self.ctx, "script": path.relative_to(self.work).as_posix()})
            self.checked_hash = None
            output = run_helper("script", context, timeout=self.budget["check_seconds"],
                                memory_mb=self.budget["memory_mb"], cancelled=self.cancelled)
            return {"output": self.credentials.redact(output), "status": "passed"}
        if name == "write_actions":
            path = confined(self.work, args["path"])
            actions = args["actions"]
            if not isinstance(actions, (str, list)) or len(actions) > 1_000_000:
                raise ValueError("Provide a compact digit string or integer array with up to 1,000,000 actions")
            if isinstance(actions, str):
                if any(char not in "123456" for char in actions):
                    raise ValueError("Compact action strings accept only ASCII digits 1 through 6")
                actions = [int(char) for char in actions]
            data = write_actions(path, actions)
            encoding = encoding_for(actions)
            self.checked_hash = None
            return {"written": args["path"], "action_count": len(actions), "bytes": len(data),
                    "bytes_per_action": 1 if encoding == ACTION_ENCODING else 2, "action_encoding": encoding}
        if name == "read_actions":
            path = confined(self.areas[args["area"]], args["path"], existing=True)
            data = read_actions(path)
            legacy = isinstance(data, bytes)
            preview = data[:20000]
            return {"action_count": len(data), "actions": "".join(map(str, preview)) if legacy else list(preview),
                    "action_encoding": ACTION_ENCODING if legacy else WIDE_ACTION_ENCODING, "truncated": len(data) > 20000}
        if name == "list_files":
            root = self.areas[args["area"]]
            return {"files": [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
                              for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                              and (self.stage == 1 or args["area"] != "stage1" or p.name in stage1_files(self.ctx))][:500]}
        if name == "read_file":
            root = self.areas[args["area"]]
            path = confined(root, args["path"], existing=True)
            if path.suffix == ".bin":
                raise ValueError("Use read_actions for binary action paths")
            start = max(1, int(args.get("start_line", 1)))
            count = min(240, max(1, int(args.get("line_count", 120))))
            lines = path.read_text(encoding="utf-8").splitlines()
            content = "\n".join(f"{index + 1}: {line}" for index, line in enumerate(lines) if start - 1 <= index < start - 1 + count)
            return {"total_lines": len(lines), "content": content[:20000], "truncated": len(content) > 20000}
        if name == "write_file":
            path = confined(self.work, args["path"])
            if path.suffix not in {".json", ".py", ".txt", ".md"} or any(part.startswith(".") for part in Path(args["path"]).parts):
                raise ValueError("Only visible JSON, Python, text, and Markdown artifacts may be written")
            content = args["content"]
            if len(content) > MAX_WRITE_CHARACTERS:
                raise ValueError(f"Write content exceeds {MAX_WRITE_CHARACTERS} characters")
            mode = args.get("mode", "replace")
            if mode not in {"replace", "append"}:
                raise ValueError("Write mode must be replace or append")
            if mode == "append" and path.exists():
                content = path.read_text(encoding="utf-8") + content
            if len(content.encode()) > 2_000_000 or self.credentials.redact(content) != content:
                raise ValueError("Artifact is too large or contains a configured credential")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            self.checked_hash = None
            return {"written": args["path"], "bytes": len(content.encode())}
        if name == "probe_search":
            if self.stage != 5:
                raise ValueError("Search probes are available only in stage 5")
            count = len(read_json(self.work / "campaigns.json")["levels"])
            if not count:
                raise ValueError("No campaign maps to probe")
            self.probe_round += 1
            seconds = min(self.budget["search_seconds"], 5 * 2 ** min(self.probe_round - 1, 7))
            context = self.work.parent / "checks" / (str(time.time_ns()) + ".json")
            write_json(context, {**self.ctx, "budget": {**self.budget,
                "search_seconds": seconds, "max_expansions": min(self.budget["max_expansions"], 10_000 * 2 ** min(self.probe_round - 1, 7))}})
            self.checked_hash = None
            run_helper("search", context, timeout=min(count * seconds + 30, self.budget["max_seconds"]),
                       memory_mb=self.budget["memory_mb"], cancelled=self.cancelled)
            return {**read_json(context.with_suffix(".result.json")), "scope": "diagnostic_model_paths_only",
                    "results_file": "search_results.json", "formal_stage6_required": True}
        if name == "check":
            for filename in required_files(self.ctx, REQUIRED_FILES):
                if not (self.work / filename).is_file():
                    raise ValueError(f"Required artifact missing: {filename}")
            context_path = self.work.parent / "checks" / (str(time.time_ns()) + ".json")
            write_json(context_path, self.ctx)
            run_helper("validate", context_path, timeout=self.budget["check_seconds"],
                       memory_mb=self.budget["memory_mb"], cancelled=self.cancelled)
            result = read_json(context_path.with_suffix(".result.json"))
            self.checked_hash = self.artifact_digest()
            self.event("check_passed", result=result)
            return result
        if name == "finish":
            if self.checked_hash is None or self.checked_hash != self.artifact_digest():
                raise ValueError("Run check successfully after the last artifact modification")
            return {"finished": True}
        raise ValueError("Unknown agent tool")

