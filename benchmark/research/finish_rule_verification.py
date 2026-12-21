from pathlib import Path
p=Path('prompts/stage5.txt');s=p.read_text();s=s.replace('check victory and actual triggered_rules, including resources at','check victory and mode-aware rule coverage, including resources at');s+='''
Read stage2/rule_cases.json verification modes when interpreting teaching coverage.
Transition objectives require actual events. Invariant objectives are exercised by
physical exposure and valid runtime structure/actions. Observation objectives require
contrasting values at their declared state_paths during the winning replay. Inspect
covered_rules and coverage_modes, not triggered_rules alone. Never require synthetic
action-vocabulary or fog events. Do not modify the stage2 verification plan to make
an unsuitable map pass. Solution certificates bind that plan as well as game code.
''';p.write_text(s)
p=Path('prompts/stage4.txt');s=p.read_text();s+='''
Read stage2/rule_cases.json verification modes. Design objectives appropriate to
transition, invariant and observation rules; not every objective is a trigger event.
Observation objectives need a winning path that changes the declared visible information.
''';p.write_text(s)
p=Path('docs/FORMAT.md');s=p.read_text();s+='''

## 分类规则在后续步骤中的覆盖

第二步的验证分类也用于路径覆盖，防止后续再次要求结构或观察规则伪造事件。搜索结果中 `triggered_rules` 保留真实事件，`covered_rules` 记录已覆盖目标，`coverage_modes` 说明依据。动作规则需执行事件；结构约束需在地图中暴露且路径状态具有声明字段、动作接口有效；观察约束需在路径上产生声明可见信息的实际变化。路径覆盖不是对自然语言规则的独立证明。

解证书绑定 `rule_cases.json` 和分类验证器的哈希，回放重新计算证据，不信任搜索结果中自行填写的覆盖列表。修改验证计划后必须重新签发证书，旧证书会失效。
''';p.write_text(s)
p=Path('tests/test_rule_verification.py');s=p.read_text();old="path.write_text(path.read_text().replace('([0] if self.x == 0 else [0,1])', '[0]'))\n        game = load_module(path).create_game()";new="path.write_text(path.read_text().replace('([0] if self.x == 0 else [0,1])', '[0]').replace(\n            'return ((\"move\",)', 'return (\"visibility\",)+((\"move\",)'))\n        game = load_module(path).create_game()";assert old in s;s=s.replace(old,new);s=s.replace("        self.assertTrue(result['won'])\n        self.assertNotIn('visibility', result['covered_rules'])","        self.assertTrue(result['won'])\n        self.assertIn('visibility', result['triggered_rules'])\n        self.assertNotIn('visibility', result['covered_rules'])");p.write_text(s)
