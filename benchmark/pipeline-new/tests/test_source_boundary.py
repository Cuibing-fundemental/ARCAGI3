"""Original game materials belong exclusively to the extraction stage."""
from pathlib import Path
import tempfile
import unittest

from pipeline_new.actions import ACTION_ENCODING, WIDE_ACTION_ENCODING, encode_click
from pipeline_new.agent import ArtifactTools
from pipeline_new.common import digest, file_hash, read_json, write_json
from pipeline_new.manager import make_context
from pipeline_new.models import RuleFile
from pipeline_new.processes import run_helper
from pipeline_new.runtime import validate
from pipeline_new.store import Store
from .fixtures import prepare


class SourceBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.store = Store(self.root / 'data')
        source = Path(self.ctx['source_root']) / 'game.py'
        manifest = [{'path': 'game.py', 'sha256': file_hash(source), 'bytes': source.stat().st_size}]
        self.project = {'id': 'fixture', 'game_id': 'fixture', 'source_root': self.ctx['source_root'],
                        'source_manifest': manifest, 'source_digest': digest(manifest)}

    def tearDown(self):
        self.temp.cleanup()

    def test_action_tools_round_trip_legacy_and_coordinate_paths(self):
        tools = ArtifactTools(self.store, 'actions', self.ctx, {}, lambda: False)
        values = [7, encode_click(63, 21), 6]
        for path, actions, encoding in (('legacy.bin', '126', ACTION_ENCODING),
                                         ('wide.bin', values, WIDE_ACTION_ENCODING)):
            with self.subTest(path=path):
                written = tools.execute_tool('write_actions', {'path': path, 'actions': actions})
                restored = tools.execute_tool('read_actions', {'area': 'work', 'path': path})
                self.assertEqual(written['bytes'], (tools.work / path).stat().st_size)
                self.assertEqual(written['action_encoding'], encoding)
                self.assertEqual(restored, {'action_count': 3, 'actions': actions,
                                            'action_encoding': encoding, 'truncated': False})

    def test_rules_require_no_source_locations_and_ignore_legacy_locations(self):
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        schema = RuleFile.model_json_schema()
        self.assertNotIn('source_refs', schema['$defs']['Rule']['properties'])
        self.assertNotIn('SourceRef', schema['$defs'])
        rules = read_json(Path(self.ctx['work']) / 'core_rules.json')
        rules['rules'][0]['source_refs'] = [{'path': '../missing.py', 'start_line': 999}]
        restored = RuleFile.model_validate(rules).model_dump()
        self.assertNotIn('source_refs', restored['rules'][0])

    def test_only_stage1_checks_source_snapshot_or_receives_its_location(self):
        original = Path(self.ctx['source_root']) / 'game.py'
        original.write_text('raise RuntimeError("Changed original source")\n')
        with self.assertRaisesRegex(ValueError, 'Source snapshot hash changed'):
            make_context(self.store, self.project, 1, self.root / 'work', self.ctx['budget'])
        original.unlink()
        for stage in range(1, 7):
            self.store.publish('fixture', stage, Path(self.ctx['inputs'][str(stage)]), 'fixture-task')
            context = make_context(self.store, self.project, stage + 1, self.root / 'work', self.ctx['budget'])
            self.assertNotIn('source_root', context)
            self.assertNotIn('source_manifest', context)
            self.assertEqual(context['source_digest'], self.project['source_digest'])

    def test_all_downstream_model_tools_and_scripts_exclude_source(self):
        original = Path(self.ctx['source_root']) / 'game.py'
        original.unlink()
        self.store.save_task({'id': 'boundary', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
        # Legacy contexts with nonempty source manifests must also stop reading source.
        for stage in range(2, 6):
            with self.subTest(stage=stage):
                ctx = {**self.ctx, 'stage': stage, 'work': self.ctx['inputs'][str(stage)],
                       'source_manifest': self.project['source_manifest']}
                tools = ArtifactTools(self.store, 'boundary', ctx, {}, lambda: False)
                self.assertNotIn('source', tools.areas)
                for name in ('list_files', 'read_file', 'read_actions'):
                    with self.assertRaisesRegex(ValueError, 'available only in stage 1'):
                        tools.execute_tool(name, {'area': 'source', 'path': 'game.py'})
                script = Path(ctx['work']) / 'probe.py'
                script.write_text('import os\nassert "SOURCE_ROOT" not in globals()\n'
                                  'assert "SOURCE_ROOT" not in os.environ\n'
                                  'assert "source_root" not in PIPELINE_CONTEXT\n'
                                  'assert "source_manifest" not in PIPELINE_CONTEXT\n')
                context = self.root / f'probe-{stage}.json'
                write_json(context, {**ctx, 'script': script.name})
                run_helper('script', context, timeout=10)
                self.assertEqual(validate(ctx)['status'], 'passed')
