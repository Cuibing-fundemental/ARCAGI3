"""Logical map ownership and downstream generation must be source-independent."""
import copy
from pathlib import Path
import tempfile
import unittest

from pipeline_new.common import read_json, write_json
from pipeline_new.runtime import replay_all, search_all, validate
from .fixtures import DOMAIN_CODE, prepare


class LogicalMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ctx = prepare(Path(self.temp.name))
        self.stage2 = Path(self.ctx['inputs']['2'])

    def tearDown(self):
        self.temp.cleanup()

    def stage(self, number):
        self.ctx.update(stage=number, work=self.ctx['inputs'][str(number)])

    def test_custom_map_fields_work_through_all_seven_stages(self):
        original = read_json(Path(self.ctx['inputs']['1']) / 'maps.json')
        original['entity_types'] = {'opaque_sprite': {}}
        original['maps'] = [{'id': 'source-layout', 'width': 64, 'height': 64,
            'entities': [{'id': 'raw', 'type': 'opaque_sprite', 'position': [40, 50], 'properties': {}, 'rule_ids': []}],
            'initial': {'source_seed': 99}, 'goals': [{'source_tag': 'opaque'}], 'rule_ids': [], 'data': {}}]
        write_json(Path(self.ctx['inputs']['1']) / 'maps.json', original)
        protocol = read_json(self.stage2 / 'map_protocol.json')
        protocol['map_schema'] = {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'length': {'type': 'integer', 'minimum': 1, 'maximum': 20},
            'spawn': {'type': 'integer', 'minimum': 0}, 'target': {'type': 'integer', 'minimum': 0}},
            'required': ['id', 'length', 'spawn', 'target'], 'additionalProperties': False}
        protocol['rule_bindings']['move']['exposure_schema'] = {'required': ['spawn']}
        protocol['rule_bindings']['goal']['exposure_schema'] = {'required': ['target']}
        protocol['variant_fields'] = ['/length', '/spawn', '/target']
        protocol['unordered_fields'] = []
        write_json(self.stage2 / 'map_protocol.json', protocol)
        write_json(self.stage2 / 'example_maps.json', {'schema_version': 'pipeline-new/example-maps/v1',
            'game_id': 'fixture', 'maps': [{'id': 'logic-example', 'length': 3, 'spawn': 0, 'target': 2}]})
        code = DOMAIN_CODE.replace('level["initial"]["x"]', 'level["spawn"]')
        code = code.replace('level["goals"][0]["x"]', 'level["target"]').replace('level["width"]', 'level["length"]')
        (self.stage2 / 'game.py').write_text(code)
        cases = read_json(self.stage2 / 'rule_cases.json')
        for case in cases['cases']:
            case['map_id'] = 'logic-example'
        write_json(self.stage2 / 'rule_cases.json', cases)
        path = Path(self.ctx['inputs']['5']) / 'campaigns.json'
        package = read_json(path)
        for entry, length in zip(package['levels'], (3, 4, 5)):
            entry['map'] = {'id': entry['variant'], 'length': length, 'spawn': 0, 'target': length - 1}
        write_json(path, package)
        for stage in range(1, 6):
            self.stage(stage)
            if stage == 5:
                search_all(self.ctx)
            self.assertEqual(validate(self.ctx)['status'], 'passed')
        self.stage(6)
        self.assertEqual(search_all(self.ctx)['levels'], 3)
        self.stage(7)
        self.assertEqual(replay_all(self.ctx)['campaigns'], 3)

    def test_original_maps_are_not_required_after_stage1(self):
        (Path(self.ctx['inputs']['1']) / 'maps.json').unlink()
        for stage in (2, 3, 4, 5):
            self.stage(stage)
            self.assertEqual(validate(self.ctx)['status'], 'passed')

    def test_fifth_stage_rejects_maps_outside_the_new_schema(self):
        path = Path(self.ctx['inputs']['5']) / 'campaigns.json'
        package = read_json(path)
        package['levels'][0]['map']['width'] = 'not-an-integer'
        write_json(path, package)
        self.stage(5)
        with self.assertRaisesRegex(ValueError, 'violates map_schema'):
            validate(self.ctx)

    def test_winning_path_must_cover_a_published_example_map(self):
        path = self.stage2 / 'rule_cases.json'
        cases = read_json(path)
        example = read_json(self.stage2 / 'example_maps.json')['maps'][0]
        for case in cases['cases']:
            case.pop('map_id')
            case['level'] = copy.deepcopy(example)
        write_json(path, cases)
        self.stage(2)
        with self.assertRaisesRegex(ValueError, 'winning path on an example map'):
            validate(self.ctx)

    def test_protocol_bindings_detect_hidden_future_mechanics(self):
        rule_path = Path(self.ctx['inputs']['1']) / 'additional_rules.json'
        rules = read_json(rule_path)
        rule = read_json(Path(self.ctx['inputs']['1']) / 'core_rules.json')['rules'][0]
        rule = {**rule, 'id': 'rotate', 'dependencies': ['move']}
        rules['rules'] = [rule]
        write_json(rule_path, rules)
        protocol = read_json(self.stage2 / 'map_protocol.json')
        protocol['map_schema']['properties']['switches'] = {'type': 'array', 'items': {'type': 'string'}}
        protocol['rule_bindings']['rotate'] = {'description': 'Rotation switches expose rotation.',
            'exposure_schema': {'required': ['switches'], 'properties': {'switches': {'contains': {'const': 'rotate'}}}}}
        write_json(self.stage2 / 'map_protocol.json', protocol)
        path = Path(self.ctx['inputs']['4']) / 'curriculum.json'
        course = read_json(path)
        course['stages'].append({**course['stages'][0], 'id': 'rotation', 'prerequisites': ['intro'],
                                 'new_rules': ['rotate'], 'available_rules': ['move', 'goal', 'rotate']})
        write_json(path, course)
        path = Path(self.ctx['inputs']['5']) / 'campaigns.json'
        package = read_json(path)
        package['levels'][0]['map']['switches'] = ['rotate']
        write_json(path, package)
        self.stage(5)
        with self.assertRaisesRegex(ValueError, 'exposure disagrees with map protocol'):
            validate(self.ctx)

    def test_reordering_or_metadata_changes_do_not_create_variants(self):
        path = Path(self.ctx['inputs']['5']) / 'campaigns.json'
        package = read_json(path)
        package['levels'][1]['map'] = copy.deepcopy(package['levels'][0]['map'])
        package['levels'][1]['map']['id'] = 'renamed'
        package['levels'][1]['map']['data'] = {'note': 'different metadata'}
        package['levels'][1]['map']['entities'].reverse()
        write_json(path, package)
        self.stage(5)
        with self.assertRaisesRegex(ValueError, 'different non-decorative'):
            validate(self.ctx)

    def test_invalid_or_annotation_dependent_protocols_are_rejected(self):
        path = self.stage2 / 'map_protocol.json'
        original = read_json(path)
        self.stage(2)
        for label in ('remote-ref', 'missing-rule', 'invalid-schema', 'missing-field', 'annotation'):
            protocol = copy.deepcopy(original)
            if label == 'remote-ref':
                protocol['map_schema']['$ref'] = 'https://untrusted.invalid/schema'
            elif label == 'missing-rule':
                protocol['rule_bindings'].pop('goal')
            elif label == 'invalid-schema':
                protocol['map_schema']['properties']['width'] = {'type': 'invalid-type'}
            elif label == 'missing-field':
                protocol['variant_fields'] = ['/not-defined']
            else:
                protocol['rule_bindings']['goal']['exposure_schema'] = {
                    'required': ['rule_ids'], 'properties': {'rule_ids': {'contains': {'const': 'goal'}}}}
            write_json(path, protocol)
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate(self.ctx)
