"""Publication and backward repair acceptance tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pipeline_new.common import read_json, write_json
from pipeline_new.runtime import validate, search_all, load_game
from pipeline_new.game_base import TracedGameBase, TransitionOutcome, transition_outcome
from pipeline_new.store import Store
from pipeline_new.worker import run, repair_plan
from .fixtures import prepare, DOMAIN_CODE


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.ctx.update(stage=5, work=self.ctx['inputs']['5'])

    def tearDown(self):
        self.temp.cleanup()

    def test_publication_requires_current_replayed_certificate(self):
        work = Path(self.ctx['work'])
        certificate = work / 'solution_certificate.json'
        certificate.unlink()
        with self.assertRaisesRegex(ValueError, 'requires solution_certificate'):
            validate(self.ctx)
        search_all(self.ctx)
        self.assertTrue(validate(self.ctx)['witnesses_verified'])
        game = Path(self.ctx['inputs']['2']) / 'game.py'
        game.write_text(game.read_text() + '\n# New game revision\n')
        with self.assertRaisesRegex(ValueError, 'stale'):
            validate(self.ctx)
        search_all(self.ctx)
        path = work / 'paths/0001.bin'
        path.write_bytes(bytes([3]) * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'must win'):
            validate(self.ctx)

    def test_accepted_map_is_frozen_during_repair(self):
        self.ctx['frozen_levels'] = {'A': 'different-hash'}
        with self.assertRaisesRegex(ValueError, 'already accepted'):
            validate(self.ctx)

    def test_traced_game_requires_one_event_producing_hook(self):
        game = Path(self.ctx['inputs']['2']) / 'game.py'
        code = DOMAIN_CODE.replace('GameBase, GameStatus', 'TracedGameBase, TransitionOutcome, GameStatus')
        code = code.replace('Domain(GameBase[State])', 'Domain(TracedGameBase[State])')
        start = code.index('    def transition(')
        end = code.index('    def get_status', start)
        code = code[:start] + '''    def resolve_transition(self, state, action):
        next_state = State(max(0,min(state.width-1,state.x+(-1 if action==3 else 1))),state.goal,state.width)
        events = (("move",) if state.x!=next_state.x else ())+(("goal",) if next_state.x==next_state.goal and state.x!=state.goal else ())
        return TransitionOutcome(next_state, events)
''' + code[end:]
        start = code.index('    def triggered_rules(')
        end = code.index('def create_game', start)
        game.write_text(code[:start] + code[end:])
        self.ctx.update(stage=2, work=str(game.parent), require_traced_game=True)
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        model = load_game(self.ctx)
        state = model.initial_game(read_json(game.parent / 'example_maps.json')['maps'][0], 0)
        with patch.object(type(model), 'resolve_transition', wraps=model.resolve_transition) as resolve:
            outcome = transition_outcome(model, state, 4)
            self.assertEqual(resolve.call_count, 1)
            self.assertEqual(outcome.events, ('move',))
        with self.assertRaisesRegex(TypeError, 'Do not override'):
            class Bad(type(model)):
                def triggered_rules(self, state, action, next_state):
                    return ('invented',)

    def test_failure_routes_and_unknown_budget(self):
        work = self.root / 'failure'; work.mkdir()
        for reason, target in [('teaching_objective_bypassed', 5), ('incomplete_model', 5),
                               ('impure_transition', 2), ('time_limit', 6), ('expansion_limit', 6)]:
            write_json(work / 'search_results.json', {'results': [{'status': 'unknown', 'reason': reason}]})
            plan = repair_plan(6, work, ValueError(reason), 1)
            self.assertEqual(plan['target'], target)
            if target == 6:
                self.assertEqual(plan['kind'], 'search_pending')
        self.assertEqual(repair_plan(7, work, ValueError('frame mismatch'), 1)['target'], 3)

    def test_controller_repairs_and_revalidates_without_resetting_usage(self):
        store = Store(self.root / 'data')
        store.publish('project', 5, Path(self.ctx['work']), 'task')
        store.save_task({'id': 'task', 'project_id': 'project', 'stage': 6, 'continuous': True,
                         'status': 'running', 'attempts': [], 'budget': self.ctx['budget'],
                         'usage': {'5': {'requests': 17, 'tokens': 100, 'seconds': 10}}})
        visited = []
        def execute(store, task_id, stage, repair):
            visited.append(stage)
            if len(visited) == 1:
                work = self.root / 'attempt/work'; work.mkdir(parents=True)
                write_json(work / 'search_results.json', {'results': [
                    {'level_id': 'A', 'status': 'candidate'},
                    {'level_id': 'B', 'status': 'rejected', 'reason': 'teaching_objective_bypassed'}]})
                store.update_task(task_id, attempts=[{'stage': 6, 'directory': str(work.parent)}])
                raise ValueError('Teaching bypass')
            if stage == 5:
                self.assertEqual(set(repair['frozen_levels']), {'A'})
                self.assertEqual(store.task(task_id)['usage']['5']['requests'], 17)
        with patch('pipeline_new.worker.run_stage', side_effect=execute):
            run(store, 'task')
        self.assertEqual(visited, [6, 5, 6, 7])
        self.assertEqual(store.task('task')['status'], 'complete')
        self.assertEqual(store.task('task')['repair_rounds'], 1)

    def test_controller_stops_at_cumulative_round_limit(self):
        store = Store(self.root / 'data')
        store.save_task({'id': 'task', 'project_id': 'project', 'stage': 6, 'continuous': True,
                         'status': 'running', 'attempts': [], 'budget': {**self.ctx['budget'], 'max_repair_rounds': 1}})
        calls = []
        def fail(store, task_id, stage, repair):
            calls.append(stage)
            work = self.root / f'failure{len(calls)}/work'; work.mkdir(parents=True)
            write_json(work / 'search_results.json', {'results': [{'status': 'unknown', 'reason': 'time_limit'}]})
            store.update_task(task_id, attempts=[{'stage': stage, 'directory': str(work.parent)}])
            raise TimeoutError('Search pending')
        with patch('pipeline_new.worker.run_stage', side_effect=fail), self.assertRaises(TimeoutError):
            run(store, 'task')
        self.assertEqual(calls, [6, 6])
