import unittest

from pipeline_new.common import ROOT, file_hash, load_module
from arcengine import ActionInput, GameAction


class LS20SourceTests(unittest.TestCase):
    def test_bundled_original_source_loads_and_executes_on_real_engine(self):
        path = ROOT / 'examples' / 'ls20' / 'source' / 'ls20.py'
        self.assertEqual(file_hash(path), '67cc85888eeef68f125cbb5f5fb158e9ca455d6bca46b171790f556fcabf934e')
        module = load_module(path, 'original_ls20')
        self.assertEqual(len(module.levels), 7)
        game = module.Ls20()
        frame = game.perform_action(ActionInput(id=GameAction.ACTION1), raw=True)
        self.assertTrue(frame.frame)
        self.assertEqual(frame.frame[-1].shape, (64, 64))
