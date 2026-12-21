"""Python SDK -> isolated dsh subagent -> restricted pipeline MCP tools.

The local gateway only forwards/account model transport. All agent decisions,
tool-call rounds, context management, and session persistence belong to dsh.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import threading
import time
import uuid

from deepseek_harness import DeepSeekHarness
import httpx

from .visual_assets import required_files
from .agent import ArtifactTools, MAX_WRITE_CHARACTERS, REQUIRED_FILES, TOOLS, endpoint
from .common import ROOT, canonical, read_json, write_json
from .models import Budget
from .processes import run_helper


def completion_token_field(model):
    # The configured V4 Flash route ignores max_tokens and reserves 128k output
    # tokens unless the Chat Completions max_completion_tokens field is supplied.
    return "max_completion_tokens" if model == "deepseek-v4-flash" else "max_tokens"


class BudgetGateway:
    def __init__(self, tools: ArtifactTools):
        self.tools = tools
        self.output_token_limit = tools.budget.get("max_output_tokens", Budget().max_output_tokens)
        self.provider_output_cap = self.output_token_limit
        self.secret = "local-" + uuid.uuid4().hex
        self.lock = threading.RLock()
        self.started = time.monotonic()
        self.previous_seconds = tools.usage()["seconds"]
        self.error = None
        self.failure = None

    def usage(self):
        data = self.tools.usage()
        data["seconds"] = self.previous_seconds + time.monotonic() - self.started
        return data

    def account(self, **changes):
        with self.lock:
            value = self.usage(); value.update(changes); self.tools.save_usage(value)
            return value

    def stop_reason(self):
        usage, budget = self.usage(), self.tools.budget
        if self.tools.cancelled():
            return "Task cancelled"
        if usage["seconds"] >= budget["max_seconds"]:
            return self.budget_failure("time", "Stage time budget exhausted")
        if usage["requests"] >= budget["max_requests"]:
            return self.budget_failure("requests", "Stage model-request budget exhausted")
        if usage["tokens"] >= budget["max_tokens"]:
            return self.budget_failure("tokens", "Stage token budget exhausted")
        return None

    def budget_failure(self, kind, reason, **details):
        with self.lock:
            if self.failure is not None:
                return self.error
            usage = self.account()
            fields = {"time": ("seconds", "max_seconds"), "requests": ("requests", "max_requests"), "tokens": ("tokens", "max_tokens")}
            usage_field, limit_field = fields[kind]
            used, limit = usage[usage_field], self.tools.budget[limit_field]
            if kind == "time":
                used = round(used, 3)
            self.error = f"{reason}: used={used}, limit={limit}, remaining={max(0, limit - used)}"
            if details:
                self.error += "; " + ", ".join(f"{key}={value}" for key, value in details.items())
            self.failure = {"budget_type": kind, "reason": reason, "used": used, "limit": limit,
                            "remaining": max(0, limit - used), "usage": usage, "details": details}
            self.tools.event("budget_exhausted", error=self.error, **self.failure)
            return self.error

    def forward(self, body, *, on_headers=None, on_chunk=None):
        with self.lock:
            if reason := self.stop_reason():
                self.error = reason
                raise ValueError(reason)
            usage = self.usage()
            estimate = len(canonical(body)) // 3 + 128
            remaining = self.tools.budget["max_tokens"] - usage["tokens"] - estimate
            requested_caps = [int(body[key]) for key in ("max_tokens", "max_completion_tokens") if key in body]
            requested_cap = min(requested_caps, default=self.output_token_limit)
            if requested_cap < 1:
                raise ValueError("Requested output token limit must be positive")
            minimum_output = min(128, self.output_token_limit, requested_cap)
            output_cap = min(self.output_token_limit, self.provider_output_cap, requested_cap, remaining)
            if output_cap < minimum_output:
                raise ValueError(self.budget_failure("tokens", "Stage token budget exhausted",
                    stop_reason="insufficient_budget_for_next_request", estimated_input_tokens=estimate,
                    minimum_output_tokens=minimum_output, minimum_request_tokens=estimate + minimum_output))
            # Limit the actual outbound request; failed calls retain reservations.
            cap_field = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
            if completion_token_field(self.tools.profile.get("model")) == "max_completion_tokens":
                cap_field = "max_completion_tokens"
            body.pop("max_tokens", None)
            body.pop("max_completion_tokens", None)
            body[cap_field] = output_cap
            prior = usage["tokens"]
            reserved = estimate + output_cap
            usage = self.account(requests=usage["requests"] + 1, tokens=prior + reserved,
                                 estimated_tokens=usage.get("estimated_tokens", 0) + reserved)
            self.tools.event("api_request", request=usage["requests"], reserved_tokens=reserved,
                             output_token_limit=output_cap, executor="dsh_sdk")
        timeout_seconds = max(1, self.tools.budget["max_seconds"] - usage["seconds"])
        chunks = []
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=min(30, timeout_seconds)),
                              trust_env=False, follow_redirects=False) as client:
                with client.stream("POST", endpoint(self.tools.profile["base_url"]),
                        headers={"Authorization": "Bearer " + self.tools.profile["api_key"]}, json=body) as response:
                    mime = response.headers.get("content-type", "application/json")
                    if on_headers is not None and not response.is_error:
                        on_headers(response.status_code, mime)
                    for chunk in response.iter_bytes():
                        if self.tools.cancelled():
                            raise ValueError("Task cancelled")
                        if self.usage()["seconds"] >= self.tools.budget["max_seconds"]:
                            raise ValueError(self.budget_failure("time", "Stage time budget exhausted"))
                        chunks.append(chunk)
                        if on_chunk is not None and not response.is_error:
                            on_chunk(chunk)
        except httpx.TimeoutException as exc:
            error = f"API request timed out: {type(exc).__name__}, limit_seconds={timeout_seconds}"
            self.tools.event("api_request_failed", error=error, timeout_seconds=timeout_seconds, usage=self.usage())
            raise TimeoutError(error) from None
        except Exception as exc:
            self.tools.event("api_request_failed", error=self.tools.credentials.redact(str(exc))[:4000],
                             error_type=type(exc).__name__, usage=self.usage())
            raise
        raw = b"".join(chunks)
        text = raw.decode("utf-8", errors="replace")
        if response.is_error:
            self.tools.event("api_request_failed", http_status=response.status_code,
                             error=self.tools.credentials.redact(text)[:4000])
        actual = None
        try:
            packets = [json.loads(line[5:].strip()) for line in text.splitlines()
                       if line.startswith("data:") and line[5:].strip() != "[DONE]"] if "event-stream" in mime else [json.loads(text)]
            for packet in packets:
                value = packet.get("usage", {}).get("total_tokens")
                if isinstance(value, int) and value >= 0:
                    actual = value
        except (ValueError, AttributeError):
            pass
        if actual is not None:
            with self.lock:
                current = self.tools.usage()
                self.account(tokens=current["tokens"] - reserved + actual,
                             estimated_tokens=current.get("estimated_tokens", 0) - reserved)
        if self.tools.usage()["tokens"] > self.tools.budget["max_tokens"]:
            self.budget_failure("tokens", "Provider usage exceeded the stage token budget")
        self.tools.event("api_response", http_status=response.status_code, usage=self.usage(), executor="dsh_sdk",
                         usage_source="provider" if actual is not None else "conservative_estimate")
        if response.is_error:
            # Some compatible routes enforce a smaller context than advertised.
            # Retry only an explicit context rejection with provider-reported
            # input length, before committing error headers to the SDK client.
            context_match = re.search(r"maximum context length of (\d+) tokens", text)
            input_match = re.search(r"(\d+) tokens from the input messages", text)
            if response.status_code == 400 and context_match and input_match:
                available = int(context_match[1]) - int(input_match[1]) - 1024
                if min(4096, self.output_token_limit) <= available < output_cap:
                    self.provider_output_cap = available
                    self.tools.event("context_output_cap_adjusted", previous_cap=output_cap, output_token_limit=available,
                                     context_tokens=int(context_match[1]), input_tokens=int(input_match[1]))
                    body[cap_field] = available
                    return self.forward(body, on_headers=on_headers, on_chunk=on_chunk)
            if on_headers is not None:
                on_headers(response.status_code, mime)
            if on_chunk is not None:
                on_chunk(raw)
        return response.status_code, mime, raw

    def start(self):
        gateway = self
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args):
                pass
            def send(self, status, value, content_type="application/json"):
                raw = value if isinstance(value, bytes) else canonical(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers(); self.wfile.write(raw)
            def do_GET(self):
                self.send(405, {"error": "POST required"})
            def do_DELETE(self):
                self.send(200, {})
            def do_POST(self):
                stream_started = False
                try:
                    if self.headers.get("Authorization") != "Bearer " + gateway.secret:
                        self.send(401, {"error": "Unauthorized"}); return
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8_000_000:
                        raise ValueError("Request too large")
                    body = json.loads(self.rfile.read(size))
                    if self.path.endswith("/chat/completions"):
                        def start_stream(status, mime):
                            nonlocal stream_started
                            self.send_response(status)
                            self.send_header("Content-Type", mime)
                            self.send_header("Transfer-Encoding", "chunked")
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("X-Accel-Buffering", "no")
                            self.end_headers()
                            self.wfile.flush()
                            stream_started = True
                        def write_chunk(chunk):
                            if chunk:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                        gateway.forward(body, on_headers=start_stream, on_chunk=write_chunk)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        return
                    if self.path != "/mcp":
                        self.send(404, {"error": "Not found"}); return
                    request_id, method = body.get("id"), body.get("method")
                    if request_id is None:
                        self.send(202, b""); return
                    if method == "initialize":
                        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                                  "serverInfo": {"name": "pipeline-stage-tools", "version": "1.0"},
                                  "instructions": "Use the pipeline tools to inspect inputs, write artifacts, check and finish."}
                    elif method == "tools/list":
                        result = {"tools": [{"name": row["function"]["name"], "description": row["function"]["description"],
                                             "inputSchema": row["function"]["parameters"]} for row in TOOLS]}
                    elif method == "tools/call":
                        params = body["params"]
                        try:
                            if gateway.tools.cancelled():
                                raise ValueError("Task cancelled")
                            value = gateway.tools.execute_tool(params["name"], params.get("arguments", {}))
                            text = gateway.tools.credentials.redact(canonical(value))
                            result = {"content": [{"type": "text", "text": text}], "isError": False}
                            preview = json.loads(text)
                            if isinstance(preview, dict):
                                preview = preview.get("content", preview.get("output", preview))
                            if not isinstance(preview, str):
                                preview = json.dumps(preview, ensure_ascii=False, indent=2)
                            gateway.tools.event("tool_result", tool=params["name"], content=preview[:20000],
                                                preview_truncated=len(preview) > 20000)
                        except Exception as exc:
                            text = gateway.tools.credentials.redact(str(exc))[-16000:]
                            result = {"content": [{"type": "text", "text": text}], "isError": True}
                            gateway.tools.event("tool_error", tool=params["name"], error=text)
                    elif method == "ping":
                        result = {}
                    else:
                        self.send(200, {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not supported"}}); return
                    self.send(200, {"jsonrpc": "2.0", "id": request_id, "result": result})
                except Exception as exc:
                    if stream_started:
                        # A new JSON response would corrupt an already-started SSE stream.
                        self.close_connection = True
                        return
                    self.send(429 if gateway.error else 502, {"error": {"message": gateway.tools.credentials.redact(str(exc)),
                              "type": "pipeline_budget_exhausted" if gateway.failure else "pipeline_gateway_error"}})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def close(self):
        self.account()
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)


def dsh_patch(gateway, model, max_tokens):
    # JSON is valid YAML; no external plugin installation is needed.
    disabled = ["persistent-bash", "persistent-pwsh", "tool-fs", "tool-working-directory", "llm-deepseek",
                "session-log-deepseek", "plugin-package-inventory-deepseek", "deepseek-llm-api-extensions"]
    rows = [{"id": key, "disabled": True} for key in disabled]
    # Let the stage watchdog own the deadline instead of a fixed five-minute SDK timeout.
    remaining_seconds = max(1, gateway.tools.budget["max_seconds"] - gateway.usage()["seconds"])
    stream_timeout_ms = math.ceil(remaining_seconds * 1000) + 1000
    rows.append({"insert": [
        {"id": "pipeline-llm", "name": "@deepseek-ai/dsh-llm-pi-ai", "config": {"providers": {
            "pipeline": {"apiKeyEnv": "PIPELINE_GATEWAY_KEY", "api": "openai-completions", "baseURL": gateway.url + "/v1",
                         "streamIdleTimeoutMs": stream_timeout_ms, "timeoutMs": stream_timeout_ms,
                         "retryPolicy": {"mode": "normal", "maxRetries": 0},
                          "models": [{"id": model, "contextWindow": 131072 if model == "deepseek-v4-flash" else max(131072, max_tokens + 131072), "maxTokens": max_tokens}],
                         "compat": {"maxTokensField": completion_token_field(model), "supportsDeveloperRole": False}}}}},
        {"id": "pipeline-mcp", "name": "@deepseek-ai/dsh-mcp-client", "config": {
            "serverName": "pipeline", "transport": "streamable-http", "url": gateway.url + "/mcp",
            "headers": {"Authorization": "Bearer " + gateway.secret}, "startupTimeoutMs": 15000,
            "toolCallTimeoutMs": (gateway.tools.budget["check_seconds"] + 15) * 1000,
            "reconnect": {"enabled": False}, "failOnStartupError": True}}]})
    return rows


class DshAgent:
    def __init__(self, store, task_id, ctx, profile, cancelled):
        self.tools = ArtifactTools(store, task_id, ctx, profile, cancelled)

    def run(self):
        tools = self.tools
        gateway = BudgetGateway(tools).start()
        output_token_limit = gateway.output_token_limit
        root = tools.work.parent
        patch = root / "dsh.patch.yml"
        write_json(patch, dsh_patch(gateway, tools.profile["model"], output_token_limit))
        home = root / "dsh-home"
        home.mkdir(exist_ok=True)
        session_id = f"pipeline-stage-{tools.stage}-{uuid.uuid4().hex[:12]}"
        state_path = root / "dsh-session.json"
        restoring = state_path.exists()
        if restoring:
            session_id = read_json(state_path).get("session_id", session_id)
        write_json(state_path, {"session_id": session_id, "dsh_home": str(home), "profile": "sdk-minimal"})
        harness = DeepSeekHarness(profile="sdk-minimal", dsh_home=str(home), cwd=str(tools.work),
            provider="pipeline", model=tools.profile["model"], max_tokens=output_token_limit,
            patches=(str(patch),), env={"PIPELINE_GATEWAY_KEY": gateway.secret,
            "DSH_SYSTEM_PROMPT": (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").replace(
                "{{MAX_OUTPUT_TOKENS}}", str(output_token_limit))},
            initialize_timeout_seconds=45, request_timeout_seconds=45, shutdown_timeout_seconds=3)
        watch_done = threading.Event()
        limit_error = []
        def watch():
            while not watch_done.wait(0.2):
                # Request count is enforced before the next request by the gateway;
                # allow the last admitted request to finish and be checked.
                if tools.cancelled() or gateway.usage()["seconds"] >= tools.budget["max_seconds"] or gateway.error:
                    reason = "Task cancelled" if tools.cancelled() else gateway.error
                    if not reason:
                        reason = gateway.budget_failure("time", "Stage time budget exhausted")
                    limit_error.append(reason)
                    harness.close()
                    return
        watcher = threading.Thread(target=watch, daemon=True); watcher.start()
        def notification(note):
            if note.method == "session.status":
                tools.event("dsh_status", session_id=note.payload.get("sessionId"), status=note.payload.get("status"))
            elif note.method == "session.event":
                event = note.payload.get("event", {})
                kind = event.get("type", "")
                # Tool bodies and reasoning stay in local dsh sessions, not UI events.
                if kind in {"turn/end", "tool/call", "tool/result", "agent/status"}:
                    details = {}
                    if kind == "turn/end":
                        reason = event.get("data", {}).get("reason", {})
                        details["finish_reason"] = reason
                    tools.event("dsh_event", event_type=kind, session_id=note.payload.get("sessionId"), **details)
        try:
            tools.event("dsh_subagent_started", session_id=session_id, profile="sdk-minimal", sdk_version="0.2.2rc2",
                        per_request_output_limit=output_token_limit)
            harness.start()
            session = harness.resume_session(session_id) if restoring else harness.start_session(session_id)
            if restoring:
                session.set_working_directory(str(tools.work))
            brief = {"game_id": tools.ctx["game_id"], "stage": tools.stage, "required_files": required_files(tools.ctx, REQUIRED_FILES),
                     "require_visual_assets": tools.ctx.get("require_visual_assets", False),
                     "require_search_actions": tools.ctx.get("require_search_actions", False),
                     "reference_preview": tools.ctx.get("reference_preview", False),
                     "require_course_visual": tools.ctx.get("require_course_visual", False),
                     "require_reference_contract": tools.ctx.get("require_reference_contract", False),
                     "areas": list(tools.areas), "required_teaching_stages": tools.budget.get("teaching_stages", 0),
                     "per_request_output_tokens": output_token_limit, "max_write_chunk_characters": MAX_WRITE_CHARACTERS}
            if tools.stage == 1:
                brief["source_manifest"] = tools.ctx["source_manifest"]
            stage_prompt = (ROOT / "prompts" / f"stage{tools.stage}.txt").read_text(encoding="utf-8")
            prompt = stage_prompt + "\n\n" + canonical(brief)
            prompt += "\nUse mcp__pipeline__read_file to read contracts/FORMAT.md and contracts/INTERFACES.md first. All work must use the pipeline MCP tools."
            if restoring:
                prompt = ("Resume the current stage using its existing work files and prior analysis. Do not restart source extraction. "
                          'First inspect independent review feedback, then call check with {"scope":"current_stage"}. '
                          'Only finish after addressing review findings and passing the check; a passing check alone does not resolve review findings. '
                          "If it fails, inspect only the relevant files and repair the reported issue. "
                          "Use the replace_text tool for exact local edits; preserve working code instead of repeatedly rewriting the entire module. "
                          f"The output cap is now {output_token_limit} tokens. The old 12000-character write restriction no longer applies; "
                          "write complete code artifacts when practical, up to 2000000 UTF-8 bytes per file. "
                          "A prior malformed or truncated tool call was not executed; use a valid JSON object for every tool argument.\n" + canonical(brief))
                if tools.stage == 2:
                    prompt += ("\nAcceptance has changed to rule_game_consistency: implement a reasonable game from stage1 "
                               "rules and define a fresh logical map format. Original-source equivalence is not required. Do not read original source or "
                               "continue old source probes. Do not write reference.py or source_cases.json. Produce "
                               "rule_cases.json with explicit expected states, statuses and triggered rules instead. "
                               "Document reasonable interpretations in assumptions. Preserve reusable rule logic. "
                               "The game contract requires game.py:create_game(), State(StateBase) with to_json(self), and "
                               "Game(TracedGameBase[State]) from pipeline_new.game_base. Read templates/game.py "
                               "and contracts/INTERFACES.md. Migrate existing rule logic without restarting source analysis. "
                               "Implement resolve_transition returning TransitionOutcome(state, events), initial_game, get_actions, get_status, validate_level, exposed_rules. "
                               "When require_search_actions is true, implement search_actions explicitly. "
                               "Declare coordinate_clicks for games with screen clicks and preserve native ACTION7 when applicable. "
                               "Inherit transition and triggered_rules. get_status returns GameStatus. Inherit reset/get_state/step, "
                               "is_goal/is_terminal, serialize_state, fingerprint and __init__ unchanged. "
                               "Migrate legacy domain.py/create_domain without discarding correct rule logic.")
                elif tools.stage == 3:
                    prompt += ("\nThe adapter contract now requires create_adapter(game, levels, seed) returning "
                               "an AdapterBase subclass from pipeline_new.adapter_base. Read templates/adapter.py "
                               "and contracts/INTERFACES.md. Implement render_state and inherit the base action converters. "
                               "Inherit all lifecycle methods unchanged; migrate old module functions while preserving rendering.")
                prompt += "\nCurrent complete stage requirements:\n" + stage_prompt
            review_prompt = ""
            if (tools.work / "review_feedback.txt").is_file():
                review_prompt = ("\nIndependent review findings (must be addressed even if existing checks pass):\n"
                                 + (tools.work / "review_feedback.txt").read_text(encoding="utf-8")
                                 + "\nVerify each finding against current files and add regression probes for confirmed issues. "
                                 "Preserve correct code and use the fixed check tool to validate repairs.")
                prompt += review_prompt
            if tools.stage >= 2:
                prompt += ("\nRules now declare scope=logic or scope=presentation; missing scope means logic. "
                           "Stage 2 implements logic only. Exclude presentation IDs from Domain exposure/events, "
                           "rule cases, map bindings and curriculum/BFS objectives. Stage 3 implements presentation "
                           "using the model-curated original artwork and its usage notes from visual_assets.json when supplied. Do not edit "
                           "published upstream rules or temporary rule_inputs copies. "
                           "Original source is available only in stage 1. Do not read, import, execute or reconstruct "
                           "the original game script in later stages; use generated artifacts only. "
                           "Logical maps are now owned by stage 2: game.py, map_protocol.json, example_maps.json "
                           "and rule_cases.json are required there. Original stage1 maps are reference material only "
                           "and are not curriculum inputs. When reference_preview is true, convert their layouts for preview only. Read contracts/FORMAT.md and contracts/INTERFACES.md. "
                           "Stages 3 through 7 use the stage2 JSON Schema, rule bindings and example maps. "
                           "Stage 5 campaigns must conform to that protocol, not to original map/entity types. "
                           "On resume, preserve useful rule logic and migrate map inputs to this contract.")
            malformed_responses = 0
            context_recoveries = 0
            while True:
                result = session.run(prompt, on_notification=notification)
                if gateway.error:
                    raise RuntimeError(gateway.error)
                if limit_error:
                    raise RuntimeError(limit_error[0])
                if result.finish_reason == "max-tokens":
                    if reason := gateway.stop_reason():
                        raise RuntimeError(reason)
                    tools.event("dsh_output_truncated", session_id=session_id, per_request_output_limit=output_token_limit,
                                message="Continue the same session and split large artifacts into append writes")
                    prompt = ("The last model response reached its per-request output limit. Continue this task. "
                              "Inspect existing artifacts first; incomplete tool arguments were not committed. "
                              "Split large files into small write_file calls: first mode=replace, then mode=append. "
                              "Do not rewrite an entire large file in one response. Run check and finish when complete.")
                    continue
                if result.finish_reason != "completed":
                    reason = next((event.get("data", {}).get("reason", {}) for event in reversed(result.events)
                                   if event.get("type") == "turn/end"), {})
                    details = tools.credentials.redact(canonical(reason))[:4000]
                    if reason.get("error", {}).get("code") == "CONTEXT_WINDOW_EXCEEDED" and context_recoveries < 3:
                        context_recoveries += 1
                        if stop := gateway.stop_reason():
                            raise RuntimeError(stop)
                        session_id = f"pipeline-stage-{tools.stage}-recovery-{uuid.uuid4().hex[:12]}"
                        session = harness.start_session(session_id)
                        write_json(state_path, {"session_id": session_id, "dsh_home": str(home), "profile": "sdk-minimal"})
                        gateway.provider_output_cap = gateway.output_token_limit
                        tools.event("dsh_context_recovered", session_id=session_id, recovery_attempt=context_recoveries,
                                    message="Start a fresh context with existing artifacts and unchanged stage usage")
                        prompt = ("Continue the same stage from existing work files after context exhaustion. "
                                  "Do not restart extraction or rewrite correct artifacts. First list work files, "
                                  "read work/review_feedback.txt if present, then call check with "
                                  '{"scope":"current_stage"}. Repair the reported failures with focused edits. '
                                  "Read only relevant upstream rules, contracts and files. The check remains authoritative.\n"
                                  + stage_prompt + "\n" + canonical(brief) + review_prompt)
                        continue
                    if reason.get("error", {}).get("code") == "MALFORMED_RESPONSE" and malformed_responses < 3:
                        malformed_responses += 1
                        tools.event("dsh_response_rejected", error=details, recovery_attempt=malformed_responses,
                                    message="Ask the same subagent to retry with valid tool-call JSON; no invalid call was executed")
                        prompt = ("Your last response contained invalid tool-call JSON and was not executed. "
                                  'Retry with a valid JSON object. For check or finish, use {"scope":"current_stage"} with no trailing text. '
                                  "Existing artifacts are preserved. Run check, repair failures, then finish.")
                        continue
                    raise RuntimeError(f"dsh subagent finished with {result.finish_reason}: {details}")
                malformed_responses = 0
                if tools.usage()["requests"] < 1:
                    raise ValueError("Stage completed without an actual model request")
                try:
                    check = tools.execute_tool("check", {})
                    tools.execute_tool("finish", {})
                    return {"status": "passed", "executor": "deepseek-harness-sdk", "sdk_version": "0.2.2rc2",
                            "session_id": session_id, "profile": "sdk-minimal", "api_usage": gateway.usage(),
                            "provider_id": tools.profile["id"], "model": tools.profile["model"], "check": check}
                except Exception as exc:
                    if reason := gateway.stop_reason():
                        raise RuntimeError(reason) from exc
                    prompt = "The independent stage checks failed. Repair artifacts using the pipeline tools, rerun check, then finish.\n" + tools.credentials.redact(str(exc))[-16000:]
                    tools.event("check_failed", error=prompt[-16000:])
        except Exception as exc:
            if gateway.error:
                raise RuntimeError(gateway.error) from exc
            if limit_error:
                raise RuntimeError(limit_error[0]) from exc
            raise
        finally:
            watch_done.set(); watcher.join(timeout=2)
            harness.close()
            gateway.close()
