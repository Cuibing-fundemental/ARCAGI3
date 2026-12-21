from pathlib import Path
import copy
import tempfile
import unittest

from pipeline_new.agent import ArtifactTools
from pipeline_new.common import read_json, write_json
from pipeline_new.runtime import validate, run_script
from pipeline_new.store import Store
from pipeline_new.visual_assets import PALETTE, validate_assets
from .fixtures import prepare


def package():
    return {'schema_version': 'pipeline-new/visual-assets/v1', 'game_id': 'fixture',
            'summary': 'Original fixture shapes and target meanings.', 'palette': PALETTE,
            'assets': {'player': {'description': 'Player glyph', 'roles': ['player'],
                'usage': 'Render the current player position; zero is visible.', 'pixels': [[-1, 0], [9, -1]],
                'applicable_maps': ['original']}},
            'bindings': [{'role': 'player', 'asset_ids': ['player'], 'usage': 'Bind the player position.'}]}


class ArtworkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ctx = prepare(self.root)
        self.ctx.update(require_visual_assets=True, reference_preview=True)
        self.assets = Path(self.ctx['inputs']['1']) / 'visual_assets.json'
        write_json(self.assets, package())
        original = read_json(Path(self.ctx['inputs']['2']) / 'example_maps.json')['maps'][0]
        write_json(Path(self.ctx['inputs']['2']) / 'reference_maps.json', {
            'schema_version': 'pipeline-new/reference-maps/v1', 'game_id': 'fixture',
            'maps': [{'source_id': 'original', 'map': original, 'notes': 'Unchanged layout'}]})

    def tearDown(self):
        self.temp.cleanup()

    def test_assets_reject_wrong_palette_and_missing_references(self):
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        for kind in ('palette', 'asset', 'map'):
            value = package()
            if kind == 'palette':
                value['palette'] = list(reversed(PALETTE))
            elif kind == 'asset':
                value['bindings'][0]['asset_ids'] = ['missing']
            else:
                value['assets']['player']['applicable_maps'] = ['missing']
            write_json(self.assets, value)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate(self.ctx)

    def test_material_tools_and_script_projection_expose_curated_artwork(self):
        self.ctx.update(stage=2, work=self.ctx['inputs']['2'])
        store = Store(self.root / 'data')
        store.save_task({'id': 'art', 'project_id': 'fixture', 'status': 'running'})
        tools = ArtifactTools(store, 'art', self.ctx, {}, lambda: False)
        self.assertIn('visual-assets/v1', tools.execute_tool('read_file', {
            'area': 'stage1', 'path': 'visual_assets.json'})['content'])
        tools.execute_tool('read_file', {'area': 'stage1', 'path': 'maps.json'})
        script = Path(self.ctx['work']) / 'check_projection.py'
        script.write_text('from pathlib import Path\nassert (Path(PIPELINE_CONTEXT["inputs"]["1"])/"visual_assets.json").is_file()\nassert (Path(PIPELINE_CONTEXT["inputs"]["1"])/"maps.json").is_file()\n')
        import os
        cwd = Path.cwd()
        try:
            run_script({**self.ctx, 'script': script.name})
        finally:
            os.chdir(cwd)
        self.ctx['reference_preview'] = False
        with self.assertRaisesRegex(ValueError, 'Original maps'):
            tools.execute_tool('read_file', {'area': 'stage1', 'path': 'maps.json'})

    def test_reference_maps_render_through_actual_adapter_without_campaigns(self):
        self.ctx.update(stage=2, work=self.ctx['inputs']['2'])
        self.assertEqual(validate(self.ctx)['reference_maps'], 1)
        self.ctx.update(stage=3, work=self.ctx['inputs']['3'])
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            validate(self.ctx)
        target = Path(self.ctx['work']) / 'visual_assets.json'
        target.write_bytes(self.assets.read_bytes())
        self.assertEqual(validate(self.ctx)['status'], 'passed')
        frame = read_json(Path(self.ctx['work']) / 'reference_frames.json')['frames'][0]
        self.assertEqual(frame['source_id'], 'original')
        self.assertEqual(frame['pixels'][0][0], 9)
        self.assertEqual(frame['pixels'][0][2], 11)
        value = package(); value['summary'] = 'Changed'
        write_json(target, value)
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            validate(self.ctx)
