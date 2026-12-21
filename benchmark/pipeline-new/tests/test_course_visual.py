import json
from pathlib import Path
import re
import tempfile
import unittest

from pipeline_new.common import ROOT, read_json, write_json
from pipeline_new.runtime import validate
from pipeline_new.visual_assets import PALETTE, stage1_files
from .fixtures import prepare


class CourseVisualTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ctx = prepare(Path(temp.name), require_search_actions=True)
        self.ctx["require_course_visual"] = True
        self.stage1, self.stage2, self.stage3 = (Path(self.ctx["inputs"][str(i)]) for i in (1, 2, 3))
        self.spec = read_json(self.stage1 / "visual_probe.json")

    def test_normal_course_requires_both_real_frames(self):
        self.assertEqual(validate(self.ctx)["course_visual_probe"]["region_changed_pixels"], 2)
        self.assertNotIn("visual_probe_expected.json", stage1_files(self.ctx))
        validate({**self.ctx, "stage": 2, "work": str(self.stage2)})
        ctx = {**self.ctx, "stage": 3, "work": str(self.stage3)}
        self.assertEqual(validate(ctx)["differing_pixels"], [0, 0])
        path = self.stage3 / "adapter.py"
        path.write_text(path.read_text().replace("pixels[0][state.x]=9", "pixels[0][state.x]=9 if state.x==0 else 8"))
        with self.assertRaisesRegex(ValueError, "after the reference action; 1 differing pixels"):
            validate(ctx)

    def test_rejects_no_visible_change_in_named_region(self):
        write_json(self.stage1 / "visual_probe.json", {**self.spec, "region": [10, 10, 11, 11]})
        with self.assertRaisesRegex(ValueError, "no visible effect"):
            validate(self.ctx)

    def test_palette_is_identical_for_authoring_validation_and_display(self):
        self.assertEqual(read_json(ROOT / "templates/visual_assets.json")["palette"], PALETTE)
        for file in ("app.ts", "app.js"):
            match = re.search(r"const palette = (\[.*?\])", (ROOT / "web" / file).read_text())
            self.assertEqual(json.loads(match[1].replace("'", '"')), PALETTE)
