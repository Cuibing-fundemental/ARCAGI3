"""Actual Linux SDK/dsh/MCP protocol tests using an explicitly fake model server.

These tests are offline integration checks, never real API/game acceptance.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
import shutil
import time
from unittest.mock import patch

import httpx

from pipeline_new.common import canonical, read_json, write_json
from pipeline_new.dsh_agent import DshAgent
from pipeline_new.dsh_agent import BudgetGateway, dsh_patch
from pipeline_new.agent import ArtifactTools
from pipeline_new.models import Budget
from pipeline_new.secrets import Credentials
from pipeline_new.store import Store
from .fixtures import prepare


class FakeModel:
    def __init__(self, batches, *, truncate_at=(), hold_stream=None, first_chunk_delay=0, http_status=200, error_message='Fixture provider error'):
        self.batches = list(batches); self.requests = []; self.auth = []; self.truncate_at = set(truncate_at)
        self.hold_stream = hold_stream
        self.first_chunk_delay = first_chunk_delay
        self.finished = threading.Event()
        self.http_status = http_status
        self.error_message = error_message
    def __enter__(self):
        fixture = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fixture.requests.append(payload); fixture.auth.append(self.headers.get("Authorization"))
                batch = fixture.batches.pop(0) if fixture.batches else []
                batch = [(name, {'scope':'current_stage'} if name in {'check','finish'} and not args else args) for name,args in batch]
                calls = [{"index": index, "id": f"call-{len(fixture.requests)}-{index}", "type": "function",
                          "function": {"name": "mcp__pipeline__" + name, "arguments": json.dumps(args)}}
                         for index, (name, args) in enumerate(batch)]
                delta = {"role": "assistant", "content": "" if calls else "Test task complete."}
                if calls: delta["tool_calls"] = calls
                chunks = [{"id": "fake", "object": "chat.completion.chunk", "created": 1, "model": payload["model"],
                           "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                          {"id": "fake", "object": "chat.completion.chunk", "created": 1, "model": payload["model"],
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "length" if len(fixture.requests) in fixture.truncate_at else ("tool_calls" if calls else "stop")}]},
                          {"id": "fake", "object": "chat.completion.chunk", "created": 1, "model": payload["model"], "choices": [],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}]
                raw = ("".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()
                mime = 'text/event-stream'
                status = fixture.http_status.pop(0) if isinstance(fixture.http_status, list) else fixture.http_status
                if status >= 400:
                    raw = json.dumps({'error': {'message': fixture.error_message}}).encode()
                    mime = 'application/json'
                self.send_response(status); self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw))); self.end_headers()
                if fixture.first_chunk_delay:
                    time.sleep(fixture.first_chunk_delay)
                try:
                    if fixture.hold_stream is not None:
                        head, tail = raw.split(b"\n\n", 1)
                        self.wfile.write(head + b"\n\n"); self.wfile.flush()
                        fixture.hold_stream.wait(5)
                        raw = tail
                    self.wfile.write(raw); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    fixture.finished.set()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self
    def __exit__(self, *args):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)


class DshTests(unittest.TestCase):
    def test_actual_dsh_recovers_exhausted_context_without_discarding_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            store = Store(root / 'data')
            store.save_task({'id': 'context-recovery', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            error = "Requested token count exceeds the model's maximum context length of 132096 tokens. 132500 tokens from the input messages."
            with FakeModel([[], [], [('check', {}), ('finish', {})], []],
                           http_status=[400, 400, 200, 200], error_message=error) as model:
                keys = Credentials(store.root)
                public = keys.save(name='Test', base_url=model.url, model='fixture-model', api_key='test-secret')
                receipt = DshAgent(store, 'context-recovery', ctx, keys.get(public['id']), lambda: False).run()
                self.assertEqual(receipt['status'], 'passed')
                self.assertIn('-recovery-', receipt['session_id'])
                state = read_json(Path(ctx['work']).parent / 'dsh-session.json')
                self.assertEqual(state['session_id'], receipt['session_id'])
                self.assertEqual(len(model.requests), 4)
                self.assertTrue(any(e['kind'] == 'dsh_context_recovered' for e in store.events('context-recovery')))

    def test_context_rejection_retries_with_provider_input_length_before_stream_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget']['max_output_tokens'] = 65536
            store = Store(root / 'data')
            store.save_task({'id': 'context-cap', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            error = "Requested token count exceeds the model's maximum context length of 132096 tokens. 69374 tokens from the input messages and 65536 tokens for the completion."
            with FakeModel([[], [], []], http_status=[400, 200, 200], error_message=error) as model:
                profile = {'base_url': model.url, 'model': 'deepseek-v4-flash', 'api_key': 'unused'}
                tools = ArtifactTools(store, 'context-cap', ctx, profile, lambda: False)
                headers, chunks = [], []
                gateway = BudgetGateway(tools)
                status, _, _ = gateway.forward({'model': profile['model'], 'messages': [], 'max_tokens': 65536},
                    on_headers=lambda status, mime: headers.append(status), on_chunk=chunks.append)
                self.assertEqual(status, 200)
                self.assertEqual(headers, [200])
                self.assertNotIn(b'exceeds', b''.join(chunks))
                self.assertEqual(model.requests[1]['max_completion_tokens'], 61698)
                self.assertEqual(tools.usage()['requests'], 2)
                gateway.forward({'model': profile['model'], 'messages': [], 'max_tokens': 65536})
                self.assertEqual(model.requests[2]['max_completion_tokens'], 61698)

    def test_streaming_gateway_preserves_upstream_http_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            store = Store(root / 'data')
            store.save_task({'id': 'http-error', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            with FakeModel([[]], http_status=400) as model:
                tools = ArtifactTools(store, 'http-error', ctx, {'base_url': model.url, 'api_key': 'unused'}, lambda: False)
                gateway = BudgetGateway(tools).start()
                try:
                    response = httpx.post(gateway.url + '/v1/chat/completions',
                        headers={'Authorization': 'Bearer ' + gateway.secret},
                        json={'model': 'fixture-model', 'messages': []}, trust_env=False)
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json(), {'error': {'message': 'Fixture provider error'}})
                    self.assertGreater(tools.usage()['estimated_tokens'], 0)
                finally:
                    gateway.close()

    def test_interrupted_stream_keeps_reserved_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            store = Store(root / 'data')
            store.save_task({'id': 'broken-stream', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            with FakeModel([[]]) as model:
                tools = ArtifactTools(store, 'broken-stream', ctx, {'base_url': model.url, 'api_key': 'unused'}, lambda: False)
                gateway = BudgetGateway(tools)
                def disconnected(chunk):
                    raise BrokenPipeError('Fixture client disconnected')
                with self.assertRaises(BrokenPipeError):
                    gateway.forward({'model': 'fixture-model', 'messages': []}, on_chunk=disconnected)
                self.assertEqual(tools.usage()['requests'], 1)
                self.assertGreater(tools.usage()['estimated_tokens'], 0)
                events = store.events('broken-stream')
                self.assertTrue(any(row['kind'] == 'api_request_failed' for row in events))
                self.assertFalse(any(row['kind'] == 'api_response' for row in events))

    def test_gateway_forwards_first_sse_packet_before_upstream_finishes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            store = Store(root / 'data')
            store.save_task({'id': 'stream', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            release = threading.Event()
            with FakeModel([[]], hold_stream=release) as model:
                tools = ArtifactTools(store, 'stream', ctx, {'base_url': model.url, 'api_key': 'unused'}, lambda: False)
                gateway = BudgetGateway(tools).start()
                try:
                    with httpx.Client(timeout=10, trust_env=False) as client:
                        with client.stream('POST', gateway.url + '/v1/chat/completions',
                                headers={'Authorization': 'Bearer ' + gateway.secret},
                                json={'model': 'fixture-model', 'messages': [], 'stream': True}) as response:
                            self.assertEqual(response.status_code, 200)
                            self.assertEqual(response.headers['transfer-encoding'], 'chunked')
                            lines = response.iter_lines()
                            first = next(line for line in lines if line.startswith('data:'))
                            self.assertIn('chat.completion.chunk', first)
                            self.assertFalse(model.finished.is_set(), 'Gateway buffered the entire upstream response')
                            release.set()
                            remaining = list(lines)
                            self.assertIn('data: [DONE]', remaining)
                    self.assertEqual(tools.usage()['tokens'], 20)
                    self.assertEqual(tools.usage()['estimated_tokens'], 0)
                finally:
                    release.set()
                    gateway.close()

    def test_pi_ai_timeouts_follow_remaining_stage_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget']['max_seconds'] = 3600
            store = Store(root / 'data')
            store.save_task({'id': 'timeouts', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            tools = ArtifactTools(store, 'timeouts', ctx, {}, lambda: False)
            gateway = BudgetGateway(tools)
            gateway.url = 'http://127.0.0.1:1'
            with patch.object(gateway, 'usage', return_value={'seconds': 300}):
                config = dsh_patch(gateway, 'fixture-model', 8192)
            route = config[-1]['insert'][0]['config']['providers']['pipeline']
            self.assertEqual(route['streamIdleTimeoutMs'], 3_301_000)
            self.assertEqual(route['timeoutMs'], 3_301_000)

    def test_actual_dsh_honors_pi_ai_idle_timeout_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            store = Store(root / 'data')
            store.save_task({'id': 'idle-config', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            def short_idle_patch(*args):
                config = dsh_patch(*args)
                route = config[-1]['insert'][0]['config']['providers']['pipeline']
                route.update(streamIdleTimeoutMs=200, timeoutMs=5000)
                return config
            with FakeModel([[]], first_chunk_delay=.8) as model:
                keys = Credentials(store.root)
                public = keys.save(name='Test', base_url=model.url, model='fixture-model', api_key='test-secret')
                with patch('pipeline_new.dsh_agent.dsh_patch', side_effect=short_idle_patch):
                    with self.assertRaisesRegex(RuntimeError, 'stream idle timeout after 200ms'):
                        DshAgent(store, 'idle-config', ctx, keys.get(public['id']), lambda: False).run()

    def test_gateway_applies_request_cap_and_preserves_smaller_sdk_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget']['max_output_tokens'] = 2048
            store = Store(root / 'data')
            store.save_task({'id': 'output-cap', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            with FakeModel([[], [], [], []]) as model:
                profile = {'base_url': model.url, 'model': 'fixture-model', 'api_key': 'unused'}
                tools = ArtifactTools(store, 'output-cap', ctx, profile, lambda: False)
                gateway = BudgetGateway(tools)
                for field, requested, expected in [('max_tokens', 8192, 2048), ('max_tokens', 1024, 1024),
                                                   ('max_completion_tokens', 8192, 2048), ('max_tokens', 1, 1)]:
                    with self.subTest(field=field, requested=requested):
                        gateway.forward({'model': 'fixture-model', 'messages': [], field: requested})
                        self.assertEqual(model.requests[-1][field], expected)

    def test_request_cap_does_not_replace_remaining_stage_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget'].update(max_output_tokens=8192, max_tokens=1000)
            store = Store(root / 'data')
            store.save_task({'id': 'stage-cap', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            with FakeModel([[]]) as model:
                profile = {'base_url': model.url, 'model': 'fixture-model', 'api_key': 'unused'}
                tools = ArtifactTools(store, 'stage-cap', ctx, profile, lambda: False)
                tools.save_usage({'requests': 0, 'tokens': 650, 'seconds': 0})
                body = {'model': 'fixture-model', 'messages': [], 'max_tokens': 8192}
                remaining = 1000 - 650 - (len(canonical(body)) // 3 + 128)
                BudgetGateway(tools).forward(body)
                self.assertEqual(model.requests[-1]['max_tokens'], remaining)
                self.assertEqual(tools.usage()['tokens'], 670)

    def test_flash_route_uses_completion_cap_without_conflicting_legacy_field(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget']['max_output_tokens'] = 2048
            store = Store(root / 'data')
            store.save_task({'id': 'flash-cap', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            with FakeModel([[], []]) as model:
                profile = {'base_url': model.url, 'model': 'deepseek-v4-flash', 'api_key': 'unused'}
                tools = ArtifactTools(store, 'flash-cap', ctx, profile, lambda: False)
                gateway = BudgetGateway(tools)
                gateway.url = 'http://127.0.0.1:1'
                config = dsh_patch(gateway, profile['model'], 65536)
                route = config[-1]['insert'][0]['config']['providers']['pipeline']
                self.assertEqual(route['compat']['maxTokensField'], 'max_completion_tokens')
                self.assertEqual(route['models'][0]['contextWindow'], 131072)
                for caps, expected in [({'max_tokens': 8192}, 2048),
                                       ({'max_tokens': 512, 'max_completion_tokens': 8192}, 512)]:
                    gateway.forward({'model': profile['model'], 'messages': [], **caps})
                    self.assertEqual(model.requests[-1]['max_completion_tokens'], expected)
                    self.assertNotIn('max_tokens', model.requests[-1])

    def test_game_and_adapter_contracts_through_actual_dsh_checks(self):
        for stage, contract in ((2, "GameBase"), (3, "AdapterBase")):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ctx = prepare(root)
                ctx.update(stage=stage, work=ctx["inputs"][str(stage)])
                (Path(ctx['work']) / 'review_feedback.txt').write_text('Regression review: perpendicular conveyor must terminate.')
                store = Store(root / "data")
                store.save_task({"id": "contract", "project_id": "fixture", "status": "running", "usage": {}})
                with FakeModel([[('check', {})], [('finish', {})], []]) as model:
                    keys = Credentials(store.root)
                    public = keys.save(name="Test", base_url=model.url, model="fixture-model", api_key="contract-secret")
                    result = DshAgent(store, 'contract', ctx, keys.get(public['id']), lambda: False).run()
                    self.assertEqual(result['status'], 'passed')
                    self.assertIn(contract, json.dumps(model.requests[0]['messages']))
                    self.assertIn('Regression review: perpendicular conveyor must terminate.', json.dumps(model.requests[0]['messages']))
                    self.assertNotIn('source_manifest', json.dumps(model.requests[0]['messages']))
                    self.assertNotIn(ctx['source_root'], json.dumps(model.requests[0]['messages']))

    def test_truncated_turn_continues_and_large_artifacts_use_append(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            core = (Path(ctx['work']) / 'core_rules.json').read_text()
            half = len(core) // 2
            work = root / 'attempt' / 'work'; work.mkdir(parents=True)
            chunks = [[('write_file', {'path':'core_rules.json', 'content':core[:half], 'mode':'replace'})],
                      [('write_file', {'path':'core_rules.json', 'content':core[half:], 'mode':'append'})]]
            other = [('write_file', {'path':name, 'content':(Path(ctx['work'])/name).read_text()})
                     for name in ['additional_rules.json','maps.json']]
            ctx['work'] = str(work); store = Store(root / 'data')
            store.save_task({'id':'chunk-test','project_id':'fixture','status':'running','usage':{}})
            with FakeModel([[], *chunks, other, [('check',{})], [('finish',{})], []], truncate_at={1}) as model:
                keys=Credentials(store.root)
                public=keys.save(name='Test',base_url=model.url,model='fixture-model',api_key='chunk-secret')
                result=DshAgent(store,'chunk-test',ctx,keys.get(public['id']),lambda:False).run()
                self.assertEqual(result['status'],'passed')
                self.assertEqual((work/'core_rules.json').read_text(),core)
                self.assertTrue(any(row['kind']=='dsh_output_truncated' for row in store.events('chunk-test')))

    def test_each_budget_stop_logs_type_usage_and_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root); store = Store(root / 'data')
            store.save_task({'id': 'limits', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            profile = {'id': 'test', 'model': 'test', 'base_url': 'http://127.0.0.1:1', 'api_key': 'unused'}
            tools = ArtifactTools(store, 'limits', ctx, profile, lambda: False)
            for kind, field, limit_field in [('tokens', 'tokens', 'max_tokens'), ('requests', 'requests', 'max_requests'), ('time', 'seconds', 'max_seconds')]:
                with self.subTest(kind=kind):
                    usage = {'requests': 0, 'tokens': 0, 'seconds': 0}
                    usage[field] = ctx['budget'][limit_field]
                    tools.save_usage(usage)
                    gateway = BudgetGateway(tools)
                    with self.assertRaisesRegex(ValueError, 'budget exhausted.*used=.*limit='):
                        gateway.forward({'messages': []})
                    event = [row for row in store.events('limits') if row['kind'] == 'budget_exhausted'][-1]
                    self.assertEqual(event['budget_type'], kind)
                    self.assertEqual(event['limit'], ctx['budget'][limit_field])
                    self.assertGreaterEqual(event['used'], event['limit'])
            tools.save_usage({'requests': 0, 'tokens': 40, 'seconds': 0})
            ctx['budget']['max_tokens'] = 100
            gateway = BudgetGateway(tools)
            with self.assertRaisesRegex(ValueError, 'insufficient_budget_for_next_request'):
                gateway.forward({'messages': []})
            event = [row for row in store.events('limits') if row['kind'] == 'budget_exhausted'][-1]
            self.assertEqual(event['used'], 40)
            self.assertEqual(event['remaining'], 60)
            self.assertIn('minimum_request_tokens', event['details'])

    def test_dsh_budget_failure_is_not_replaced_by_generic_finish_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            work = root / 'attempt' / 'work'; work.mkdir(parents=True); ctx['work'] = str(work)
            ctx['budget']['max_tokens'] = 100
            store = Store(root / 'data')
            store.save_task({'id': 'early-limit', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            profile = {'id': 'test', 'model': 'test', 'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'unused'}
            with self.assertRaisesRegex(RuntimeError, 'Stage token budget exhausted.*used=0.*limit=100'):
                DshAgent(store, 'early-limit', ctx, profile, lambda: False).run()
            events = store.events('early-limit')
            self.assertEqual(len([row for row in events if row['kind'] == 'budget_exhausted']), 1)
            self.assertFalse(any(row['kind'] == 'api_request' for row in events))

    def test_real_sdk_spawns_dsh_and_calls_restricted_mcp_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            ctx['budget']['max_output_tokens'] = 8192
            writes = [("write_file", {"path": name, "content": (Path(ctx["work"]) / name).read_text()})
                      for name in ["core_rules.json", "additional_rules.json", "maps.json"]]
            writes.append(("write_actions", {"path": "probe.bin", "actions": "123456"}))
            writes.append(("write_file", {"path": "large.txt", "content": "x" * 20000 + "before"}))
            work = root / "attempt" / "work"; work.mkdir(parents=True); ctx["work"] = str(work)
            store = Store(root / "data")
            task = {"id": "dsh-test", "project_id": "fixture", "status": "running", "usage": {}}
            store.save_task(task)
            with FakeModel([[('read_file', {"area": "contracts", "path": "FORMAT.md"})], writes,
                            [("replace_text", {"path":"large.txt", "old":"before", "new":"after"})],
                            [("check", {})], [("finish", {})], []]) as model:
                credentials = Credentials(store.root)
                public = credentials.save(name="Test", base_url=model.url, model="fixture-model", api_key="test-upstream-secret")
                receipt = DshAgent(store, task["id"], ctx, credentials.get(public["id"]), lambda: False).run()
                self.assertEqual(receipt["executor"], "deepseek-harness-sdk")
                self.assertTrue(all(request["max_tokens"] == 8192 for request in model.requests))
                self.assertIn('The per-request output cap is 8192 tokens', json.dumps(model.requests[0]['messages']))
                self.assertGreaterEqual(receipt["api_usage"]["requests"], 5)
                names = [row["function"]["name"] for row in model.requests[0].get("tools", [])]
                self.assertIn("mcp__pipeline__write_file", names)
                self.assertNotIn("bash", names); self.assertNotIn("pwsh", names)
                self.assertTrue(all(value == "Bearer test-upstream-secret" for value in model.auth))
                self.assertNotIn("test-upstream-secret", json.dumps(model.requests))
                events = store.events(task["id"])
                self.assertTrue(any(row["kind"] == "tool_result" for row in events))
                self.assertNotIn("test-upstream-secret", json.dumps(events))
                self.assertEqual((work / "probe.bin").read_bytes(), b"\x01\x02\x03\x04\x05\x06")
                self.assertEqual((work / "large.txt").read_text(), "x" * 20000 + "after")

    def test_budget_exhaustion_and_durable_sdk_session_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ctx = prepare(root)
            writes = [("write_file", {"path": name, "content": (Path(ctx["work"]) / name).read_text()})
                      for name in ["core_rules.json", "additional_rules.json", "maps.json"]]
            first = root / "first" / "work"; first.mkdir(parents=True); ctx["work"] = str(first)
            ctx["budget"]["max_requests"] = 1
            ctx["budget"]["max_output_tokens"] = 8192
            store = Store(root / "data"); task = {"id": "resume-test", "project_id": "fixture", "status": "running", "usage": {}}
            store.save_task(task)
            with FakeModel([[], writes, [("check", {})], [("finish", {})], []]) as model:
                keys = Credentials(store.root)
                public = keys.save(name="Test", base_url=model.url, model="fixture-model", api_key="resume-secret")
                profile = keys.get(public["id"])
                with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                    DshAgent(store, task["id"], ctx, profile, lambda: False).run()
                self.assertEqual(store.task(task["id"])["usage"]["1"]["requests"], 1)
                first_request_count = len(model.requests)
                initial_session = read_json(first.parent / "dsh-session.json")["session_id"]
                second = root / "second" / "work"; second.mkdir(parents=True)
                shutil.copytree(first.parent / "dsh-home", second.parent / "dsh-home")
                shutil.copyfile(first.parent / "dsh-session.json", second.parent / "dsh-session.json")
                ctx["work"] = str(second); ctx["budget"]["max_requests"] = 10
                ctx["budget"]["max_output_tokens"] = 4096
                receipt = DshAgent(store, task["id"], ctx, profile, lambda: False).run()
                self.assertEqual(receipt["session_id"], initial_session)
                self.assertRegex(initial_session, r"^pipeline-stage-1-[a-f0-9]{12}$")
                self.assertEqual(receipt["api_usage"]["requests"], len(model.requests))
                self.assertGreater(receipt["api_usage"]["requests"], 1)
                self.assertTrue(all(request['max_tokens'] == 4096 for request in model.requests[first_request_count:]))
                self.assertTrue((second / "maps.json").exists())
                self.assertFalse((first / "maps.json").exists())
