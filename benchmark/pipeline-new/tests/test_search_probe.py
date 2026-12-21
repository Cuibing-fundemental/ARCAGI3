from pathlib import Path
import tempfile
import unittest

from pipeline_new.actions import read_actions
from pipeline_new.agent import ArtifactTools
from pipeline_new.common import read_json
from pipeline_new.store import Store
from .fixtures import prepare


class SearchProbeTests(unittest.TestCase):
    def test_probe_uses_real_search_and_does_not_publish_or_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ctx = prepare(root)
            ctx.update(stage=5, work=ctx['inputs']['5'])
            store = Store(root / 'data')
            store.save_task({'id': 'probe', 'project_id': 'fixture', 'status': 'running', 'usage': {}})
            tools = ArtifactTools(store, 'probe', ctx, {}, lambda: False)
            tools.execute_tool('check', {})
            result = tools.execute_tool('probe_search', {})
            self.assertTrue(result['formal_stage6_required'])
            rows = read_json(Path(ctx['work']) / result['results_file'])['results']
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row['status'], 'candidate')
                self.assertEqual(len(read_actions(Path(ctx['work']) / row['actions_file'])), row['solution_depth'])
            self.assertEqual(store.heads('fixture'), {})
            with self.assertRaisesRegex(ValueError, 'Run check'):
                tools.execute_tool('finish', {})
            tools.execute_tool('check', {})
            self.assertTrue(tools.execute_tool('finish', {})['finished'])
            tools.stage = 4
            with self.assertRaisesRegex(ValueError, 'only in stage 5'):
                tools.execute_tool('probe_search', {})
