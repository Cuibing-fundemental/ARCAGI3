from pathlib import Path
import tempfile
import unittest

from pipeline_new.actions import read_actions, write_actions
from pipeline_new.common import read_json, write_json
from pipeline_new.worker import copy_search_feedback


class SearchFeedbackTests(unittest.TestCase):
    def test_repair_agent_receives_the_actual_bypass_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / 'attempt', root / 'feedback'
            write_actions(source / 'paths/0001.bin', [4, 4, 2])
            package = {'results': [{'level_id': 'bypass', 'status': 'rejected',
                                   'actions_file': 'paths/0001.bin', 'missing_rules': ['collect']}]}
            write_json(source / 'search_results.json', package)
            self.assertTrue(copy_search_feedback(source, target))
            self.assertEqual(read_actions(target / package['results'][0]['actions_file']), bytes([4, 4, 2]))
            self.assertEqual(read_json(target / 'search_results.json'), package)
            write_json(source / 'search_results.json', {'results': []})
            self.assertFalse(copy_search_feedback(source, target))
            self.assertEqual(read_json(target / 'search_results.json'), package)

    def test_path_references_cannot_escape_the_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_actions(root / 'outside.bin', [1])
            source = root / 'attempt'
            write_json(source / 'search_results.json', {'results': [{'actions_file': '../outside.bin'}]})
            with self.assertRaises(ValueError):
                copy_search_feedback(source, root / 'feedback')
