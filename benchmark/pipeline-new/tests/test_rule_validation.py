"""Rule-based acceptance keeps useful checks without an original-source oracle."""
from pathlib import Path
import tempfile
import unittest

from pipeline_new.agent import ArtifactTools, REQUIRED_FILES
from pipeline_new.common import read_json, write_json
from pipeline_new.processes import run_helper
from pipeline_new.runtime import validate
from pipeline_new.store import Store
from .fixtures import prepare


class RuleValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.ctx.update(stage=2, work=self.ctx['inputs']['2'])
        self.path = Path(self.ctx['work']) / 'rule_cases.json'

    def tearDown(self):
        self.temp.cleanup()

    def test_explicit_status_and_rule_event_assertions_are_checked(self):
        original = read_json(self.path)
        cases = read_json(self.path)
        cases['cases'][0]['expectations'][-1]['status'] = 'lost'
        write_json(self.path, cases)
        with self.assertRaisesRegex(ValueError, 'Rule status mismatch'):
            validate(self.ctx)
        cases = original
        cases['cases'][0]['expectations'][1]['triggered_rules'] = []
        write_json(self.path, cases)
        with self.assertRaisesRegex(ValueError, 'Rule trigger mismatch'):
            validate(self.ctx)

    def test_rule_assertions_can_focus_on_relevant_state_fields(self):
        package = read_json(self.path)
        for case in package['cases']:
            for expectation in case['expectations']:
                expectation['state'] = {'x': expectation['state']['x']}
        write_json(self.path, package)
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        package['cases'][0]['expectations'][1]['state'] = {'x': 99}
        write_json(self.path, package)
        with self.assertRaisesRegex(ValueError, r'Rule expectation mismatch.*\$\.x'):
            validate(self.ctx)

    def test_triggering_a_mechanism_absent_from_the_map_is_rejected(self):
        rules_path = Path(self.ctx['inputs']['1']) / 'additional_rules.json'
        rules = read_json(rules_path)
        rule = read_json(Path(self.ctx['inputs']['1']) / 'core_rules.json')['rules'][0].copy()
        rule.update(id='phantom', reachable=False, exposure_entity_types=[])
        rules['rules'].append(rule)
        write_json(rules_path, rules)
        protocol_path = Path(self.ctx['work']) / 'map_protocol.json'
        protocol = read_json(protocol_path)
        protocol['rule_bindings']['phantom'] = {'description': 'Present only with a physical phantom object.',
                                              'exposure_schema': {'required': ['phantom']}}
        write_json(protocol_path, protocol)
        game_path = Path(self.ctx['work']) / 'game.py'
        code = game_path.read_text().replace('return (("move",)', 'return ("phantom",)+(("move",)')
        game_path.write_text(code)
        with self.assertRaisesRegex(ValueError, 'triggers mechanisms absent from its map.*phantom'):
            validate(self.ctx)

    def test_missing_rule_coverage_and_incomplete_expectations_are_rejected(self):
        original = read_json(self.path)
        cases = read_json(self.path)
        cases['cases'] = [case for case in cases['cases'] if case['id'] != 'move-boundary']
        write_json(self.path, cases)
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        cases['cases'] = [case for case in cases['cases'] if 'move' not in case['rule_ids']]
        write_json(self.path, cases)
        with self.assertRaisesRegex(ValueError, 'Missing rule evidence: move'):
            validate(self.ctx)
        original['cases'][0]['expectations'].pop()
        write_json(self.path, original)
        with self.assertRaisesRegex(ValueError, 'initial state and every action result'):
            validate(self.ctx)

    def test_duplicate_and_unknown_rule_case_references_are_rejected(self):
        original = read_json(self.path)
        cases = read_json(self.path)
        cases['cases'].append(cases['cases'][0])
        write_json(self.path, cases)
        with self.assertRaisesRegex(ValueError, 'Duplicate rule case ID'):
            validate(self.ctx)
        original['cases'][0]['rule_ids'] = ['invented-rule']
        write_json(self.path, original)
        with self.assertRaisesRegex(ValueError, 'unknown rules'):
            validate(self.ctx)

    def test_stage2_tools_and_script_context_use_rules_instead_of_source(self):
        self.assertEqual(REQUIRED_FILES[2], ['game.py', 'map_protocol.json', 'example_maps.json', 'rule_cases.json'])
        store = Store(self.root / 'data')
        store.save_task({'id': 'rules', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
        tools = ArtifactTools(store, 'rules', self.ctx, {}, lambda: False)
        self.assertNotIn('source', tools.areas)
        with self.assertRaisesRegex(ValueError, 'available only in stage 1'):
            tools.execute_tool('read_file', {'area': 'source', 'path': 'game.py'})
        with self.assertRaisesRegex(ValueError, 'Original maps are reference material'):
            tools.execute_tool('read_file', {'area': 'stage1', 'path': 'maps.json'})
        self.assertNotIn('maps.json', [row['path'] for row in tools.execute_tool('list_files', {'area': 'stage1'})['files']])
        script = Path(self.ctx['work']) / 'rule_probe.py'
        script.write_text('import os\nassert "SOURCE_ROOT" not in globals()\n'
                          'assert "SOURCE_ROOT" not in os.environ\n'
                          'assert "source_root" not in PIPELINE_CONTEXT\n'
                          'assert "source_manifest" not in PIPELINE_CONTEXT\n'
                          'assert (WORK_ROOT/"game.py").exists()\n'
                          'assert not (type(WORK_ROOT)(PIPELINE_CONTEXT["inputs"]["1"])/"maps.json").exists()\n')
        context = self.root / 'rule-script.json'
        write_json(context, {**self.ctx, 'script': script.name})
        run_helper('script', context, timeout=5)
        script.write_text('import arcengine\n')
        with self.assertRaisesRegex(ValueError, 'cannot import'):
            run_helper('script', context, timeout=5)
