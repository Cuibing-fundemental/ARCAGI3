from pathlib import Path
p=Path('pipeline_new/runtime.py');s=p.read_text(encoding='utf-8-sig')
s=s.replace('    covered, results = {}, []','    from .rule_verification import verification_plan, validate_evidence\n    plan = verification_plan(package, rules)\n    results = []',1)
s=s.replace('            checked_actions(domain, state)\n            if domain.fingerprint(domain.get_state()) != session:', '''            available = checked_actions(domain, state)
            if expected.available_actions is not None and set(available) != set(expected.available_actions):
                raise ValueError(f"Available action mismatch: {case.id}, state {index}; "
                                 f"expected {expected.available_actions}, observed {available}")
            if domain.fingerprint(domain.get_state()) != session:''',1)
s=s.replace('            covered.setdefault(rule_id, set()).add(case.kind)\n','',1)
s=s.replace('        changed_any |= changed\n', '''        if case.kind == "interaction" and len(set(case.rule_ids) & observed_rules) < 2:
            raise ValueError(f"Interaction case must exercise at least two declared rules: {case.id}")
        changed_any |= changed
''',1)
a=s.index('    missing_coverage = ');b=s.index('    if not changed_any or not won_any:',a)
s=s[:a]+'    evidence = validate_evidence(package, plan, results)\n'+s[b:]
s=s.replace('            "tested_logic_rules": sorted(rules),','            "tested_logic_rules": sorted(evidence), "rule_evidence": evidence,\n            "verification_plan_independently_proven": False,',1)
p.write_text(s)
p=Path('templates/rule_cases.json');p.write_text('{\n  "schema_version": "pipeline-new/rule-cases/v2",\n  "assumptions": [],\n  "verification": {},\n  "cases": []\n}\n')
