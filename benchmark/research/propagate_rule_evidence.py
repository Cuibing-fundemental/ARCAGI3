from pathlib import Path
p=Path('pipeline_new/runtime.py');s=p.read_text();s=s.replace('from .search import prefix_bfs, rule_coverage','from .search import prefix_bfs')
old='''    rows = []
    for entry in package.levels:'''
new='''    from .rule_verification import verification_plan, path_rule_evidence
    plan = verification_plan(RuleCases.model_validate(read_json(artifact(ctx, 2, "rule_cases.json"))), rules)
    rows = []
    for entry in package.levels:'''
assert old in s;s=s.replace(old,new,1)
s=s.replace('''            result["triggered_rules"] = rule_coverage(domain, level, result["actions"], package.seed)
            missing = set(entry.required_rules) - set(result["triggered_rules"])''','''            evidence = path_rule_evidence(domain, level, result["actions"], plan, package.seed)
            result.update({key: value for key, value in evidence.items() if key != "won"})
            missing = set(entry.required_rules) - set(result["covered_rules"])''',1);p.write_text(s)
p=Path('pipeline_new/witnesses.py');s=p.read_text();s=s.replace('from .game_base import checked_actions, transition_outcome','from .models import RuleCases\nfrom .rule_verification import verification_plan, path_rule_evidence');s=s.replace('from .validation import artifact','from .validation import artifact, specifications')
s=s.replace('(2, "map_protocol.json"), (4, "curriculum.json")','(2, "map_protocol.json"), (2, "rule_cases.json"), (4, "curriculum.json")')
s=s.replace('"game_base": file_hash(Path(__file__).with_name("game_base.py"))','"game_base": file_hash(Path(__file__).with_name("game_base.py")),\n                   "rule_verification": file_hash(Path(__file__).with_name("rule_verification.py"))')
s=s.replace('    paths = {}','    rules = specifications(ctx)[3]\n    plan = verification_plan(RuleCases.model_validate(read_json(artifact(ctx, 2, "rule_cases.json"))), rules)\n    paths = {}',1)
a=s.index('        state = domain.initial_game(');b=s.index('        paths[row["actions_file"]]',a)
s=s[:a]+'''        evidence = path_rule_evidence(domain, entry.map, actions, plan, package.seed)
        missing = set(entry.required_rules) - set(evidence["covered_rules"])
        if not evidence["won"] or missing:
            raise ValueError(f"Witness must win and cover teaching rules: {entry.map['id']}; missing={sorted(missing)}")
'''+s[b:];s=s.replace('import copy\n','');p.write_text(s)
