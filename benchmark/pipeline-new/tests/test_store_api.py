import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import zipfile
import subprocess
import sys
import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from pipeline_new.actions import encode_click, read_actions
from pipeline_new.app import create_app
from pipeline_new.common import file_hash, read_json, write_json
from pipeline_new.manager import Manager
from pipeline_new.models import Budget
from pipeline_new.store import Store
from pipeline_new.processes import child_options, terminate_tree
from .fixtures import prepare

HEADERS = {"X-Workbench": "1"}


class StoreApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.ctx = prepare(self.root, require_search_actions=True)
        self.app = create_app(self.root / "data", testing=True)
        self.client = TestClient(self.app); self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None, None, None); self.temp.cleanup()
    def create(self):
        response = self.client.post('/api/projects', headers=HEADERS, json={"name": "Fixture", "game_id": "fixture", "source_path": self.ctx["source_root"]})
        self.assertEqual(response.status_code, 200, response.text); return response.json()

    def test_snapshots_credentials_redaction_and_local_origin(self):
        project = self.create()
        copied = Path(project["source_root"]) / "game.py"
        self.assertEqual(file_hash(copied), project["source_manifest"][0]["sha256"])
        response = self.client.post('/api/profiles', headers=HEADERS, json={"name": "Test", "base_url": "http://127.0.0.1:9999/v1", "model": "test", "api_key": "private-value"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private-value", response.text)
        self.assertNotIn("private-value", self.client.get('/api/profiles').text)
        mode = (self.root / "data" / "credentials.json").stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)
        rejected = self.client.post('/api/profiles', headers=HEADERS, json={"api_key": "new-secret", "extra": "bad"})
        self.assertNotIn("new-secret", rejected.text)
        self.assertEqual(self.client.post('/api/projects', json={}).status_code, 403)
        self.assertEqual(self.client.post('/api/projects', headers={**HEADERS, "Origin": "https://untrusted.example"}, json={}).status_code, 403)
        exported = self.client.get(f"/api/projects/{project['id']}/export")
        with zipfile.ZipFile(io.BytesIO(exported.content)) as bundle:
            self.assertFalse(any('credential' in name for name in bundle.namelist()))

    def test_stage_dependencies_staleness_and_hashes(self):
        project = self.create(); store = self.app.state.store
        response = self.client.post(f"/api/projects/{project['id']}/tasks", headers=HEADERS, json={"stage": 2})
        self.assertEqual(response.status_code, 400)
        for stage in [1, 2, 3]:
            store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        self.assertEqual(len(store.input_directories(project['id'], 4)), 3)
        store.publish(project['id'], 1, Path(self.ctx['inputs']['1']), 'new-task')
        self.assertEqual(store.heads(project['id'])['2']['status'], 'stale')
        with self.assertRaises(ValueError): store.input_directories(project['id'], 3)
        path = Path(self.ctx['inputs']['1']) / 'maps.json'; path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'modified'): store.input_directories(project['id'], 2)

    def test_review_task_preserves_published_work_and_revalidates_before_publication(self):
        from pipeline_new.worker import run
        project = self.create(); store = self.app.state.store
        for stage in (1, 2, 3, 4):
            store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        original = Path(self.ctx['inputs']['3']) / 'adapter.py'
        original_hash = file_hash(original)
        profile = self.client.post('/api/profiles', headers=HEADERS, json={
            'name': 'Test', 'base_url': 'http://127.0.0.1:9999/v1', 'model': 'fixture', 'api_key': 'unused'}).json()
        with patch.object(self.app.state.manager, '_spawn'):
            response = self.client.post(f"/api/projects/{project['id']}/tasks", headers=HEADERS, json={
                'stage': 3, 'profiles': {'3': profile['id']}, 'review_feedback': 'Review current rendering.'})
        self.assertEqual(response.status_code, 200, response.text)
        task = response.json()
        def review(agent):
            self.assertEqual(file_hash(agent.tools.work / 'adapter.py'), original_hash)
            self.assertEqual((agent.tools.work / 'review_feedback.txt').read_text(), 'Review current rendering.')
            return {'executor': 'test-fixture'}
        with patch('pipeline_new.worker.DshAgent.run', autospec=True, side_effect=review):
            run(store, task['id'])
        self.assertEqual(store.task(task['id'])['status'], 'complete')
        self.assertEqual(file_hash(original), original_hash)
        self.assertNotEqual(store.heads(project['id'])['3']['directory'], str(original.parent))
        self.assertEqual(store.heads(project['id'])['4']['status'], 'stale')

    def test_forwarded_host_access_keeps_same_origin_checks(self):
        address = 'http://192.0.2.10:8317'
        self.assertEqual(self.client.get('/api/meta', headers={'Host': '192.0.2.10:8317'}).status_code, 403)
        app = create_app(self.root / 'forwarded-data', allow_remote_hosts=True)
        with TestClient(app, base_url=address) as client:
            self.assertEqual(client.get('/api/meta').status_code, 200)
            body = {'name': 'Forwarded', 'game_id': 'fixture', 'source_path': self.ctx['source_root']}
            response = client.post('/api/projects', headers={**HEADERS, 'Origin': address}, json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(client.post('/api/projects', headers={**HEADERS, 'Origin': 'https://untrusted.example'}, json=body).status_code, 403)

    def test_http_api_profiles_and_specific_url_errors(self):
        body = {'name': 'HTTP gateway', 'model': 'test', 'api_key': 'test-key'}
        for address in ['http://192.168.1.20:8000/v1', 'http://gateway.example:8080/v1', 'https://gateway.example/v1']:
            response = self.client.post('/api/profiles', headers=HEADERS, json={**body, 'base_url': address})
            self.assertEqual(response.status_code, 200, response.text)
        rejected = {
            'http://user:password@gateway.example/v1': 'API credentials must be entered',
            'ftp://gateway.example/v1': 'http:// or https://',
            'http://gateway.example/v1?key=test': 'query string or fragment',
            'http://gateway.example:invalid/v1': 'malformed',
        }
        for address, message in rejected.items():
            response = self.client.post('/api/profiles', headers=HEADERS, json={**body, 'base_url': address})
            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn(message, response.json()['detail'])

    def test_billion_token_stage_budget_and_public_constraints(self):
        meta = self.client.get('/api/meta').json()
        self.assertEqual(meta['default_budget']['max_tokens'], 1_000_000_000)
        self.assertEqual(meta['budget_constraints']['max_tokens']['maximum'], 1_000_000_000)
        self.assertEqual(Budget(max_tokens=1_000_000_000).max_tokens, 1_000_000_000)
        with self.assertRaises(ValueError): Budget(max_tokens=1_000_000_001)

    def test_request_output_budget_metadata_validation_and_task_resume(self):
        meta = self.client.get('/api/meta').json()
        self.assertEqual(meta['default_budget']['max_output_tokens'], 65_536)
        self.assertEqual(meta['budget_constraints']['max_output_tokens']['minimum'], 1)
        self.assertEqual(meta['budget_constraints']['max_output_tokens']['maximum'], 1_000_000)
        for value in (0, -1, 1_000_001, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Budget(max_output_tokens=value)
        project = self.create()
        profile = self.client.post('/api/profiles', headers=HEADERS, json={
            'name': 'Test', 'base_url': 'http://127.0.0.1:9999/v1', 'model': 'test', 'api_key': 'test-secret'}).json()
        with patch.object(self.app.state.manager, '_spawn'):
            response = self.client.post(f"/api/projects/{project['id']}/tasks", headers=HEADERS, json={
                'stage': 1, 'profiles': {'1': profile['id']}, 'budget': {'max_output_tokens': 8192}})
            self.assertEqual(response.status_code, 200, response.text)
            task = response.json()
            self.assertEqual(task['budget']['max_output_tokens'], 8192)
            self.app.state.store.update_task(task['id'], status='failed', usage={'1': {'requests': 2, 'tokens': 100, 'seconds': 1}})
            response = self.client.post(f"/api/tasks/{task['id']}/resume", headers=HEADERS,
                                        json={'budget': {'max_output_tokens': 16384}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['budget']['max_output_tokens'], 16384)
            self.assertEqual(response.json()['usage']['1']['tokens'], 100)
        response = self.client.post(f"/api/tasks/{task['id']}/resume", headers=HEADERS,
                                    json={'budget': {'max_output_tokens': 0}})
        self.assertEqual(response.status_code, 422)

    def test_manual_revision_is_versioned_and_invalidates_downstream(self):
        project = self.create(); store = self.app.state.store
        for stage in [1, 2]: store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        original = (Path(self.ctx['inputs']['1']) / 'maps.json').read_text()
        data = json.loads(original); data['maps'][0]['data']['note'] = 'manual edit'
        response = self.client.post(f"/api/projects/{project['id']}/revision", headers=HEADERS,
            json={"stage": 1, "name": "maps.json", "content": json.dumps(data)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['2']['status'], 'stale')
        self.assertEqual((Path(self.ctx['inputs']['1']) / 'maps.json').read_text(), original)

    def test_crash_recovery_keeps_budget(self):
        project = self.create(); store = self.app.state.store
        store.save_task({"id": "crashed", "project_id": project['id'], "status": "running", "usage": {"1": {"requests": 7, "tokens": 900, "seconds": 10}}})
        manager = Manager(store)
        try:
            task = store.task('crashed')
            self.assertEqual(task['status'], 'interrupted')
            self.assertEqual(task['usage']['1']['requests'], 7)
        finally: manager.close()

    def test_rule_revision_checks_generated_rules_without_reading_original_source(self):
        project = self.create()
        work = Path(self.ctx['inputs']['1'])
        write_json(work / 'check_result.json', {'status': 'old-result'})
        self.app.state.store.publish(project['id'], 1, work, 'fixture-task')
        copied = Path(project['source_root']) / 'game.py'
        copied.chmod(0o600)
        copied.unlink()
        rules = json.loads((work / 'core_rules.json').read_text())
        rules['rules'][0]['description'] = 'Updated self-contained movement rule.'
        response = self.client.post(f"/api/projects/{project['id']}/revision", headers=HEADERS,
            json={'stage': 1, 'name': 'core_rules.json', 'content': json.dumps(rules)})
        self.assertEqual(response.status_code, 200, response.text)
        revised = Path(response.json()['1']['directory'])
        self.assertEqual(json.loads((revised / 'check_result.json').read_text())['status'], 'passed')
        self.assertEqual(json.loads((work / 'check_result.json').read_text())['status'], 'old-result')

    def test_logical_map_protocol_revision_invalidates_later_stages(self):
        project = self.create()
        project["contract_version"] = 1
        self.app.state.store.save_project(project); store = self.app.state.store
        for stage in (1, 2, 3):
            store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        protocol = json.loads((Path(self.ctx['inputs']['2']) / 'map_protocol.json').read_text())
        protocol['description'] = 'Revised logical map documentation.'
        response = self.client.post(f"/api/projects/{project['id']}/revision", headers=HEADERS,
            json={'stage': 2, 'name': 'map_protocol.json', 'content': json.dumps(protocol)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['3']['status'], 'stale')
        protocol['map_schema']['properties']['width'] = {'type': 'invalid-type'}
        response = self.client.post(f"/api/projects/{project['id']}/revision", headers=HEADERS,
            json={'stage': 2, 'name': 'map_protocol.json', 'content': json.dumps(protocol)})
        self.assertEqual(response.status_code, 400, response.text)

    def test_background_deterministic_stage_and_sse(self):
        project = self.create(); store = self.app.state.store
        for stage in range(1, 6): store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        response = self.client.post(f"/api/projects/{project['id']}/tasks", headers=HEADERS, json={"stage": 6})
        self.assertEqual(response.status_code, 200, response.text)
        task_id = response.json()['id']
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            task = store.task(task_id)
            if task['status'] in {'complete','failed'}: break
            time.sleep(.1)
        self.assertEqual(task['status'], 'complete', task.get('error'))
        self.assertEqual(store.heads(project['id'])['6']['status'], 'complete')
        stream = self.client.get(f'/api/tasks/{task_id}/events').text
        self.assertIn('stage_complete', stream); self.assertIn('event: done', stream)
        self.assertEqual(task['usage'], {})

    def test_running_task_can_be_cancelled(self):
        project = self.create(); store = self.app.state.store; manager = self.app.state.manager
        task = {"id": "cancel-test", "project_id": project['id'], "stage": 1, "status": "running", "usage": {}}
        store.save_task(task)
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], **child_options())
        manager.processes[task['id']] = process
        manager.streams[task['id']] = (self.root / 'cancel.log').open('w')
        response = self.client.post('/api/tasks/cancel-test/cancel', headers=HEADERS, json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['status'], 'cancelled')
        self.assertIsNotNone(process.poll())

    def test_background_search_replay_and_chinese_report_export(self):
        from pipeline_new.runtime import validate
        project = self.create(); store = self.app.state.store
        self.ctx.update(stage=2, work=self.ctx['inputs']['2'])
        write_json(Path(self.ctx['work']) / 'check_result.json', validate(self.ctx))
        for stage in range(1, 6): store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        # Remove both copies after extraction. Search, replay, play and export must
        # use generated artifacts even when the original script no longer exists.
        copied = Path(project['source_root']) / 'game.py'
        copied.chmod(0o600)
        copied.unlink()
        (Path(self.ctx['source_root']) / 'game.py').unlink()
        response = self.client.post(f"/api/projects/{project['id']}/tasks", headers=HEADERS, json={"stage": 6, "continuous": True})
        self.assertEqual(response.status_code, 200, response.text)
        task_id = response.json()['id']; deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            task = store.task(task_id)
            if task['status'] in {'complete','failed'}: break
            time.sleep(.1)
        self.assertEqual(task['status'], 'complete', task.get('error'))
        self.assertEqual(store.heads(project['id'])['7']['status'], 'complete')
        report = self.client.get(f"/api/projects/{project['id']}/artifact?stage=7&name=report.md")
        self.assertIn('验证报告', report.text)
        played = self.client.post(f"/api/projects/{project['id']}/play", headers=HEADERS,
                                  json={'variant': 'A', 'actions': [4, 4]})
        self.assertEqual(played.status_code, 200, played.text)
        exported = self.client.get(f"/api/projects/{project['id']}/export")
        with zipfile.ZipFile(io.BytesIO(exported.content)) as package:
            self.assertIn('stage7/report.md', package.namelist())
            self.assertIn('stage6/search_results.json', package.namelist())
            self.assertNotIn('credentials.json', package.namelist())
            self.assertFalse(any(name.startswith('source/') for name in package.namelist()))

    def test_play_request_stores_coordinate_actions_without_truncation(self):
        project = self.create()
        for stage in range(1, 6):
            self.app.state.store.publish(project['id'], stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
        route = f"/api/projects/{project['id']}/play"
        actions = [1, 7, encode_click(63, 63)]

        def inspect_play(mode, context, **kwargs):
            self.assertEqual(mode, 'play')
            ctx = read_json(context)
            self.assertEqual(ctx['action_count'], len(actions))
            self.assertEqual(read_actions(Path(ctx['actions_file'])), tuple(actions))
            write_json(context.with_suffix('.result.json'), {'coordinate_clicks': True})

        with patch('pipeline_new.app.run_helper', side_effect=inspect_play) as helper:
            response = self.client.post(route, headers=HEADERS, json={'variant': 'A', 'actions': actions})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()['coordinate_clicks'])
            for bad in (0, 8, 0xfff, 0x2000, True, '1'):
                with self.subTest(action=bad):
                    response = self.client.post(route, headers=HEADERS, json={'variant': 'A', 'actions': [bad]})
                    self.assertEqual(response.status_code, 422, response.text)
            helper.assert_called_once()
