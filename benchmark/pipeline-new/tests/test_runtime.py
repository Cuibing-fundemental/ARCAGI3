from pathlib import Path
import tempfile
import unittest

from pipeline_new.common import read_json, write_json
from pipeline_new.runtime import (checked_action, checked_game, engine_view, load_adapter, load_game,
                                  replay_all, search_all, validate)
from pipeline_new.validation import check_domain_source
from pipeline_new.processes import run_helper
from .fixtures import prepare


class RuntimeTests(unittest.TestCase):
    def setUp(self): self.temp = tempfile.TemporaryDirectory(); self.ctx = prepare(Path(self.temp.name))
    def tearDown(self): self.temp.cleanup()
    def stage(self, number): self.ctx.update(stage=number, work=self.ctx["inputs"][str(number)])

    def test_v5_requires_game_owned_search_actions_and_checks_event_equivalence(self):
        from pipeline_new.actions import encode_click
        from pipeline_new.runtime import audit_search_actions
        self.stage(2)
        legacy_game = load_game(self.ctx)
        self.ctx["require_search_actions"] = True
        with self.assertRaisesRegex(ValueError, "must implement search_actions"):
            load_game(self.ctx)

        rare = encode_click(63, 63)

        class Incomplete(type(legacy_game)):
            coordinate_clicks = True
            search_actions_complete = True

            def get_actions(self, state):
                return () if self.is_terminal(state) else (6,)

            def search_actions(self, state):
                return (encode_click(0, 0),) if self.get_actions(state) else ()

            def transition(self, state, action):
                return state

            def triggered_rules(self, state, action, next_state):
                return ("switch",) if action == rare else ()

        domain = Incomplete()
        state = domain.initial_game({"initial": {"x": 0}, "goals": [{"x": 1}], "width": 2}, 0)
        with self.assertRaisesRegex(ValueError, "misses 1 distinct successor/event"):
            audit_search_actions(domain, state)

        class Complete(Incomplete):
            def search_actions(self, state):
                return (encode_click(0, 0), rare) if self.get_actions(state) else ()

        self.assertEqual(audit_search_actions(Complete(), state),
                         {"inputs": 4096, "representatives": 2, "distinct_effects": 2, "missing_effects": 0})

    def test_rule_expectations_and_faulty_model_control(self):
        self.stage(2); result = validate(self.ctx)
        self.assertTrue(result["state_change_observed"])
        self.assertFalse(result["source_equivalence_checked"])
        self.assertEqual(len(result["cases"]), 6)
        path = Path(self.ctx["work"]) / "game.py"
        path.write_text(path.read_text().replace('state.x+(-1 if action==3 else 1)', 'state.x'))
        with self.assertRaisesRegex(ValueError, "mismatch"): validate(self.ctx)

    def test_domain_signature_failures_explain_the_protocol(self):
        self.stage(2)
        path = Path(self.ctx["work"]) / "game.py"
        original = path.read_text()
        path.write_text(original.replace("def create_game():", "def create_game(level):"))
        with self.assertRaisesRegex(ValueError, r"create_game\(\) with no arguments"):
            load_game(self.ctx)
        path.write_text(original.replace("def get_actions(self, state):", "def get_actions(self):"))
        with self.assertRaisesRegex(ValueError, r"get_actions must have signature \(self, state\)"):
            load_game(self.ctx)
        path.write_text(original.replace("    def initial_game(self, level, seed):",
                                         "    @property\n    def initial_game(self, level, seed):"))
        with self.assertRaisesRegex(ValueError, "initial_game must be an instance method"):
            load_game(self.ctx)

    def test_standalone_domain_without_base_class_is_rejected(self):
        self.stage(2)
        path = Path(self.ctx["work"]) / "game.py"
        path.write_text(path.read_text().replace("class Domain(GameBase[State]):", "class Domain:"))
        with self.assertRaisesRegex(ValueError, "must return an instance of.*GameBase"):
            load_game(self.ctx)

    def test_exposure_cannot_trust_rule_annotation_labels(self):
        self.stage(2)
        path = Path(self.ctx["work"]) / "game.py"
        path.write_text(path.read_text().replace('def exposed_rules(self, level): return ("move","goal")',
                                                'def exposed_rules(self, level): return level["rule_ids"]'))
        with self.assertRaisesRegex(ValueError, "exposed_rules trusts declarative"):
            validate(self.ctx)

    def test_rule_game_does_not_execute_source_and_accepts_inline_maps(self):
        self.stage(2)
        source = Path(self.ctx["source_root"]) / "game.py"
        source.write_text('# Original implementation is not the acceptance oracle.\n# Preserve source provenance.\nraise RuntimeError("Original source must not execute")\n')
        from .fixtures import level
        path = Path(self.ctx["work"]) / "rule_cases.json"
        package = read_json(path)
        package["assumptions"] = ["Movement uses one-cell discrete steps."]
        package["cases"][0].pop("map_id")
        package["cases"][0]["level"] = level("inline-rule-example")
        write_json(path, package)
        result = validate(self.ctx)
        self.assertEqual(result["scope"], "rule_game_consistency")
        self.assertEqual(result["assumptions"], package["assumptions"])
        self.assertFalse((Path(self.ctx["work"]) / "reference.py").exists())
        self.assertFalse((Path(self.ctx["work"]) / "source_cases.json").exists())

    def test_three_variants_search_and_real_engine_campaigns(self):
        course_path = Path(self.ctx["inputs"]["4"]) / "curriculum.json"
        course = read_json(course_path)
        course["stages"].append({**course["stages"][0], "id": "practice", "prerequisites": ["intro"]})
        write_json(course_path, course)
        package_path = Path(self.ctx["inputs"]["5"]) / "campaigns.json"
        package = read_json(package_path)
        from .fixtures import level
        package["levels"] += [{"stage_id": "practice", "variant": variant, "required_rules": [], "map": level(variant + "-practice", width)}
                              for variant, width in zip("ABC", [4, 5, 6])]
        write_json(package_path, package)
        for stage in [1, 2, 3, 4, 5]:
            self.stage(stage)
            if stage == 5:
                search_all(self.ctx)
            self.assertEqual(validate(self.ctx)["status"], "passed")
        self.stage(6); self.assertEqual(search_all(self.ctx)["levels"], 6)
        searches = read_json(Path(self.ctx["work"]) / "search_results.json")
        for result in searches["results"]:
            self.assertNotIn("actions", result)
            path = Path(self.ctx["work"]) / result["actions_file"]
            self.assertEqual(path.stat().st_size, result["action_count"])
            self.assertTrue(all(1 <= value <= 6 for value in path.read_bytes()))
        self.stage(7); self.assertEqual(replay_all(self.ctx)["campaigns"], 3)
        results = read_json(Path(self.ctx["work"]) / "replay_results.json")
        self.assertTrue(all(row["status"] == "solved" for row in results["levels"]))

    def test_adapter_negative_control(self):
        self.stage(3)
        path = Path(self.ctx["work"]) / "adapter.py"
        path.write_text(path.read_text().replace('return arc_action.id.value', 'return 3'))
        with self.assertRaisesRegex(ValueError, "differs"): validate(self.ctx)

    def test_player_offers_next_level_actions_after_a_win(self):
        from .fixtures import level
        self.stage(3); domain = load_game(self.ctx); adapter = load_adapter(self.ctx)
        levels = [level("first", 2), level("second", 3)]
        game = checked_game(adapter, domain, levels, 0)
        expected = domain.transition(domain.initial_game(levels[0], 0), 4)
        view = checked_action(game, adapter, domain, expected, 4)
        self.assertTrue(view["next_level_pending"])
        self.assertIn(4, view["actions"])
        expected = domain.transition(domain.initial_game(levels[1], 0), 4)
        checked_action(game, adapter, domain, expected, 4)
        self.assertEqual(game.level_index, 1)

    def test_fake_variant_differences_rejected(self):
        self.stage(5); path = Path(self.ctx["work"]) / "campaigns.json"; package = read_json(path)
        package["levels"][1]["map"] = {**package["levels"][0]["map"], "id": "different-id", "data": {"seed": 999}}
        write_json(path, package)
        with self.assertRaisesRegex(ValueError, "different non-decorative"): validate(self.ctx)

    def test_domain_import_boundary(self):
        path = Path(self.ctx["inputs"]["2"]) / "game.py"; path.write_text("import arcengine\n")
        with self.assertRaisesRegex(ValueError, "engine-independent"): check_domain_source(path)

    def test_generated_code_timeout_is_enforced(self):
        self.stage(2)
        path = Path(self.ctx["work"]) / "game.py"
        path.write_text(path.read_text().replace('        if self.is_terminal(state): return state', '        while True: pass'))
        context = Path(self.temp.name) / "timeout-context.json"; write_json(context, self.ctx)
        with self.assertRaises(TimeoutError): run_helper("validate", context, timeout=.5)

    def test_agent_extraction_script_has_context_and_no_credentials(self):
        from unittest.mock import patch
        self.stage(1)
        script = Path(self.ctx['work']) / 'extract.py'
        script.write_text('import json,os\nassert "DEEPSEEK_API_KEY" not in os.environ\n'
                          'assert os.environ["SOURCE_ROOT"] == str(SOURCE_ROOT)\n'
                          'assert os.environ["WORK_ROOT"] == str(WORK_ROOT)\n'
                          'assert (SOURCE_ROOT/"game.py").is_file()\n'
                          '(WORK_ROOT/"extracted.json").write_text(json.dumps({"source_files":len(list(SOURCE_ROOT.iterdir()))}))\n')
        context = Path(self.temp.name) / 'script-context.json'
        write_json(context, {**self.ctx, 'script':'extract.py'})
        with patch.dict('os.environ', {'DEEPSEEK_API_KEY':'dummy-test-secret'}):
            run_helper('script', context, timeout=5)
        self.assertEqual(read_json(Path(self.ctx['work'])/'extracted.json')['source_files'], 1)
        script.write_text('import socket\n')
        with self.assertRaisesRegex(ValueError, 'network clients'):
            run_helper('script', context, timeout=5)
