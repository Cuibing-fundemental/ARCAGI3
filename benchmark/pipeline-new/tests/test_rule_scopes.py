"""Presentation requirements must not deadlock logical game generation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline_new.common import read_json, write_json
from pipeline_new.manager import Manager
from pipeline_new.models import Rule
from pipeline_new.runtime import replay_all, search_all, validate
from pipeline_new.store import Store
from .fixtures import prepare


class RuleScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.rules_path = Path(self.ctx['inputs']['1']) / 'additional_rules.json'
        self.core_path = Path(self.ctx['inputs']['1']) / 'core_rules.json'
        self.presentation = {**read_json(self.core_path)['rules'][0], 'id': 'shape-appearance',
                             'scope': 'presentation', 'status': 'unknown', 'dependencies': ['move']}
        package = read_json(self.rules_path)
        package['rules'] = [self.presentation]
        write_json(self.rules_path, package)

    def tearDown(self):
        self.temp.cleanup()

    def stage(self, stage):
        self.ctx.update(stage=stage, work=self.ctx['inputs'][str(stage)])

    def test_unknown_artwork_does_not_block_any_logic_stage_or_arc_adapter(self):
        for stage in range(1, 6):
            self.stage(stage)
            if stage == 5:
                search_all(self.ctx)
            result = validate(self.ctx)
            self.assertEqual(result['status'], 'passed')
            if stage == 1:
                self.assertEqual(result['deferred_presentation_rules'], ['shape-appearance'])
            if stage == 2:
                self.assertEqual(result['tested_logic_rules'], ['goal', 'move'])
            if stage == 3:
                self.assertFalse(result['original_pixel_parity_checked'])
                self.assertEqual(result['presentation_rules'], ['shape-appearance'])
        self.stage(6)
        self.assertEqual(search_all(self.ctx)['levels'], 3)
        self.stage(7)
        self.assertEqual(replay_all(self.ctx)['campaigns'], 3)

    def test_legacy_cosmetic_binding_does_not_create_domain_exposure(self):
        path = Path(self.ctx['inputs']['2']) / 'map_protocol.json'
        protocol = read_json(path)
        protocol['rule_bindings']['shape-appearance'] = {
            'description': 'An old always-visible cosmetic binding.', 'exposure_schema': {}}
        write_json(path, protocol)
        self.stage(2)
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        protocol['rule_bindings']['undeclared'] = protocol['rule_bindings']['shape-appearance']
        write_json(path, protocol)
        with self.assertRaisesRegex(ValueError, 'no unknown rules'):
            validate(self.ctx)

    def test_unresolved_logic_is_rejected_at_extraction_and_before_model_start(self):
        package = read_json(self.core_path)
        package['rules'][0]['status'] = 'unknown'
        write_json(self.core_path, package)
        self.stage(1)
        with self.assertRaisesRegex(ValueError, 'Resolve logic rules in stage 1'):
            validate(self.ctx)
        store = Store(self.root / 'data')
        store.save_project({'id': 'fixture'})
        store.publish('fixture', 1, Path(self.ctx['inputs']['1']), 'historical-task')
        manager = Manager(store)
        try:
            with patch.object(manager, '_spawn') as spawn:
                with self.assertRaisesRegex(ValueError, 'downstream stages cannot edit'):
                    manager.start('fixture', 2, {}, self.ctx['budget'])
                spawn.assert_not_called()
        finally:
            manager.close()

    def test_logic_cannot_depend_on_presentation_or_report_cosmetic_events(self):
        self.assertEqual(Rule.model_validate(read_json(self.core_path)['rules'][0]).scope, 'logic')
        package = read_json(self.core_path)
        package['rules'][0]['dependencies'] = ['shape-appearance']
        package['rules'].append(self.presentation)
        write_json(self.core_path, package)
        write_json(self.rules_path, {**read_json(self.rules_path), 'rules': []})
        self.stage(1)
        with self.assertRaisesRegex(ValueError, 'cannot depend on presentation'):
            validate(self.ctx)
        package['rules'][0]['dependencies'] = []
        package['rules'].pop()
        write_json(self.core_path, package)
        write_json(self.rules_path, {**read_json(self.rules_path), 'rules': [self.presentation]})
        path = Path(self.ctx['inputs']['2']) / 'game.py'
        code = path.read_text().replace('def exposed_rules(self, level): return ("move","goal")',
                                       'def exposed_rules(self, level): return ("move","goal","shape-appearance")')
        path.write_text(code)
        self.stage(2)
        with self.assertRaisesRegex(ValueError, 'unknown rules'):
            validate(self.ctx)

    def test_curriculum_cannot_require_presentation_as_a_logic_objective(self):
        path = Path(self.ctx['inputs']['4']) / 'curriculum.json'
        course = read_json(path)
        course['stages'][0]['new_rules'] = ['shape-appearance']
        course['stages'][0]['available_rules'].append('shape-appearance')
        write_json(path, course)
        self.stage(4)
        with self.assertRaisesRegex(ValueError, 'Invalid new/review rules'):
            validate(self.ctx)
