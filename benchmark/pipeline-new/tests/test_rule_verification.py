"""Exercise semantic rule evidence through real generated-game execution."""
import copy
from pathlib import Path
import tempfile
import unittest

from pipeline_new.actions import write_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.models import RuleCases
from pipeline_new.runtime import validate, search_all, replay_all
from .fixtures import prepare


class RuleVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.work = Path(self.ctx['inputs']['2'])
        self.ctx.update(stage=2, work=str(self.work))
        self.path = self.work / 'rule_cases.json'
        self.package = read_json(self.path)
        self.package.update(schema_version='pipeline-new/rule-cases/v2', verification={
            key: {'mode': 'transition', 'rationale': 'Movement and victory have causal transition events.'}
            for key in ('move', 'goal')})
        # A single positive case per transition rule replaces the arbitrary quota.
        self.package['cases'] = [case for case in self.package['cases'] if case['kind'] == 'trigger']

    def tearDown(self):
        self.temp.cleanup()

    def run_check(self):
        write_json(self.path, self.package)
        return validate(self.ctx)

    def add_rule(self, rule_id, verification):
        path = Path(self.ctx['inputs']['1']) / 'core_rules.json'
        rules = read_json(path)
        rules['rules'].append({**rules['rules'][0], 'id': rule_id})
        write_json(path, rules)
        path = self.work / 'map_protocol.json'
        protocol = read_json(path)
        protocol['rule_bindings'][rule_id] = {'description': 'Global fixture rule.', 'exposure_schema': {}}
        write_json(path, protocol)
        path = self.work / 'game.py'
        path.write_text(path.read_text().replace('return ("move","goal")', f'return ("move","goal","{rule_id}")'))
        self.package['verification'][rule_id] = verification

    def add_invariant(self):
        self.add_rule('actions', {'mode': 'invariant', 'rationale': 'The action vocabulary is an API constraint.',
                                  'check_actions': True})
        write_actions(self.work / 'rule_paths/actions.bin', [])
        self.package['cases'].append({'id': 'available-actions', 'description': 'Only left and right are legal.',
            'map_id': 'original', 'kind': 'invariant', 'rule_ids': ['actions'],
            'actions_file': 'rule_paths/actions.bin', 'action_count': 0,
            'expectations': [{'state': {'x': 0}, 'status': 'running', 'available_actions': [3, 4]}]})

    def add_observation(self):
        self.add_rule('visibility', {'mode': 'observation', 'rationale': 'Visibility is information, not an action event.',
                                     'state_paths': ['/visible_cells']})
        path = self.work / 'game.py'
        path.write_text(path.read_text().replace('"width":self.width}',
                         '"width":self.width,"visible_cells":([0] if self.x == 0 else [0,1])}'))
        write_actions(self.work / 'rule_paths/visibility.bin', [4])
        self.package['cases'].append({'id': 'visible-area', 'description': 'Moving reveals another cell.',
            'map_id': 'original', 'kind': 'observation', 'rule_ids': ['visibility'],
            'actions_file': 'rule_paths/visibility.bin', 'action_count': 1,
            'expectations': [
                {'state': {'visible_cells': [0]}, 'status': 'running'},
                {'state': {'visible_cells': [0, 1]}, 'status': 'running', 'triggered_rules': ['move']}]})

    def test_positive_transition_evidence_does_not_require_artificial_negative_or_boundary_cases(self):
        result = self.run_check()
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['rule_evidence']['move']['case_kinds'], ['trigger'])
        self.assertFalse(result['source_equivalence_checked'])
        self.assertFalse(result['verification_plan_independently_proven'])

    def test_action_invariant_needs_no_fake_action_or_event_and_rejects_added_actions(self):
        self.add_invariant()
        self.assertEqual(self.run_check()['status'], 'passed')
        path = self.work / 'game.py'
        path.write_text(path.read_text().replace('else (3, 4)', 'else (3, 4, 5)'))
        with self.assertRaisesRegex(ValueError, 'Available action mismatch'):
            self.run_check()

    def test_invariant_requires_actual_assertions(self):
        self.add_invariant()
        self.package['cases'][-1]['expectations'][0].pop('available_actions')
        with self.assertRaisesRegex(ValueError, 'must assert available_actions'):
            self.run_check()

    def test_observation_checks_visible_information_without_fog_events(self):
        self.add_observation()
        self.assertEqual(self.run_check()['status'], 'passed')
        self.package['cases'][-1]['expectations'][-1]['state']['visible_cells'] = [0]
        with self.assertRaisesRegex(ValueError, 'Rule expectation mismatch'):
            self.run_check()

    def test_observation_cannot_be_covered_by_unrelated_or_constant_assertions(self):
        self.add_observation()
        self.package['cases'][-1]['expectations'][0]['state'] = {'x': 0}
        with self.assertRaisesRegex(ValueError, 'explicitly assert /visible_cells'):
            self.run_check()
        self.package['cases'][-1]['expectations'][0]['state'] = {'visible_cells': [0]}
        self.package['cases'][-1]['expectations'][1]['state'] = {'visible_cells': [0]}
        path = self.work / 'game.py'
        path.write_text(path.read_text().replace('([0] if self.x == 0 else [0,1])', '[0]'))
        with self.assertRaisesRegex(ValueError, 'contrasting visible information'):
            self.run_check()

    def test_omitted_rule_or_misclassified_evidence_is_rejected(self):
        original = copy.deepcopy(self.package)
        self.package['verification'].pop('goal')
        with self.assertRaisesRegex(ValueError, 'must cover exactly'):
            self.run_check()
        self.package = original
        self.package['cases'][0]['kind'] = 'invariant'
        with self.assertRaisesRegex(ValueError, 'Transition rule needs event cases'):
            self.run_check()

    def test_non_trigger_claims_still_must_be_true(self):
        self.package['cases'][0]['kind'] = 'non_trigger'
        with self.assertRaisesRegex(ValueError, 'Non-trigger case triggered'):
            self.run_check()

    def test_interaction_requires_two_executed_rules(self):
        self.package['cases'][0]['kind'] = 'interaction'
        with self.assertRaisesRegex(ValueError, 'at least two declared rules'):
            self.run_check()
        self.package['cases'][0]['rule_ids'] = ['move', 'goal']
        self.assertEqual(self.run_check()['status'], 'passed')

    def test_schema_rejects_empty_verification_and_malformed_subjects(self):
        for plan in ({}, {'move': {'mode': 'invariant', 'rationale': 'No assertions'}},
                     {'move': {'mode': 'observation', 'rationale': 'Bad pointer', 'state_paths': ['/bad~2']}}):
            package = {**self.package, 'verification': plan}
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                RuleCases.model_validate(package)
        self.add_invariant()
        for actions in ([True], [3, 3], [8], ['3']):
            self.package['cases'][-1]['expectations'][0]['available_actions'] = actions
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                RuleCases.model_validate(self.package)

    def test_observation_objective_survives_search_certificate_and_arc_replay_without_fake_events(self):
        self.add_observation()
        self.run_check()
        # Make visibility an additional teaching objective rather than a core rule.
        path = Path(self.ctx['inputs']['1']) / 'core_rules.json'
        core = read_json(path)
        extra_rule = core['rules'].pop()
        write_json(path, core)
        path = Path(self.ctx['inputs']['1']) / 'additional_rules.json'
        extra = read_json(path); extra['rules'] = [extra_rule]; write_json(path, extra)
        path = Path(self.ctx['inputs']['4']) / 'curriculum.json'
        course = read_json(path)
        course['stages'][0]['new_rules'] = ['visibility']
        course['stages'][0]['available_rules'].append('visibility')
        write_json(path, course)
        path = Path(self.ctx['inputs']['5']) / 'campaigns.json'
        package = read_json(path)
        for entry in package['levels']:
            entry['required_rules'] = ['visibility']
        write_json(path, package)
        for stage in (5, 6):
            self.ctx.update(stage=stage, work=self.ctx['inputs'][str(stage)])
            self.assertEqual(search_all(self.ctx)['levels'], 3)
        self.ctx.update(stage=5, work=self.ctx['inputs']['5'])
        self.assertTrue(validate(self.ctx)['witnesses_verified'])
        results = read_json(Path(self.ctx['inputs']['6']) / 'search_results.json')['results']
        for row in results:
            self.assertIn('visibility', row['covered_rules'])
            self.assertNotIn('visibility', row['triggered_rules'])
            self.assertEqual(row['coverage_modes']['visibility'], 'observation')
        self.ctx.update(stage=7, work=self.ctx['inputs']['7'])
        self.assertEqual(replay_all(self.ctx)['campaigns'], 3)
        # A subsequent change in the verification plan invalidates old certificates.
        self.package['verification']['visibility']['rationale'] = 'Updated evidence contract'
        write_json(self.path, self.package)
        self.ctx.update(stage=5, work=self.ctx['inputs']['5'])
        with self.assertRaisesRegex(ValueError, 'certificate is stale'):
            validate(self.ctx)

    def test_path_observation_coverage_requires_a_real_contrast_even_if_events_claim_visibility(self):
        from pipeline_new.common import load_module
        from pipeline_new.rule_verification import path_rule_evidence, verification_plan
        from pipeline_new.validation import specifications
        self.add_observation()
        self.run_check()
        path = self.work / 'game.py'
        path.write_text(path.read_text().replace('([0] if self.x == 0 else [0,1])', '[0]').replace(
            'return (("move",)', 'return ("visibility",)+(("move",)'))
        game = load_module(path).create_game()
        plan = verification_plan(RuleCases.model_validate(self.package), specifications(self.ctx)[3])
        level = read_json(self.work / 'example_maps.json')['maps'][0]
        result = path_rule_evidence(game, level, [4, 4], plan)
        self.assertTrue(result['won'])
        self.assertIn('visibility', result['triggered_rules'])
        self.assertNotIn('visibility', result['covered_rules'])
