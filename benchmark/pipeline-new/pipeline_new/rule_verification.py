"""Rule-specific evidence requirements without fabricated event coverage."""
from .common import canonical
from .models import RuleVerification


def verification_plan(package, rules):
    required = {key for key, rule in rules.items() if rule.status == "supported" and rule.reachable}
    if package.verification:
        if set(package.verification) != required:
            raise ValueError("Verification plan must cover exactly the supported reachable logic rules; "
                             f"missing={sorted(required - package.verification.keys())}, "
                             f"extra={sorted(package.verification.keys() - required)}")
        return package.verification
    # Existing v1 artifacts remain readable, without the old three-label quota.
    return {key: RuleVerification(mode="transition", rationale="Legacy event-based rule evidence")
            for key in required}


def assertion_value(state, pointer, case_id):
    value = state
    try:
        for token in pointer[1:].split("/"):
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not key.isascii() or not key.isdigit() or (len(key) > 1 and key.startswith("0")):
                    raise ValueError("Invalid array index")
                value = value[int(key)]
            else:
                value = value[key]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Rule evidence must explicitly assert {pointer}: {case_id}") from exc
    return value


def validate_evidence(package, plan, results):
    """Only inspect expectations after runtime has checked them against real states."""
    by_id = {result["id"]: result for result in results}
    evidence = {}
    for rule_id, spec in plan.items():
        cases = [case for case in package.cases if rule_id in case.rule_ids]
        if not cases:
            raise ValueError(f"Missing rule evidence: {rule_id}")
        if spec.mode == "transition":
            if any(case.kind not in {"trigger", "non_trigger", "boundary", "interaction"} for case in cases):
                raise ValueError(f"Transition rule needs event cases: {rule_id}")
            if not any(case.kind in {"trigger", "interaction"}
                       and rule_id in by_id[case.id]["triggered_rules"] for case in cases):
                raise ValueError(f"Missing positive transition evidence: {rule_id}")
        else:
            values = {pointer: set() for pointer in spec.state_paths}
            for case in cases:
                if case.kind != spec.mode:
                    raise ValueError(f"{spec.mode} rule must use {spec.mode} cases, not event labels: {rule_id}/{case.id}")
                for expectation in case.expectations:
                    if spec.check_actions and expectation.available_actions is None:
                        raise ValueError(f"Invariant must assert available_actions: {rule_id}/{case.id}")
                    for pointer in spec.state_paths:
                        value = assertion_value(expectation.state, pointer, case.id)
                        values[pointer].add(canonical(value))
            if spec.mode == "observation" and any(len(samples) < 2 for samples in values.values()):
                raise ValueError(f"Observation evidence needs contrasting visible information: {rule_id}")
        evidence[rule_id] = {**spec.model_dump(), "case_ids": [case.id for case in cases],
                             "case_kinds": sorted({case.kind for case in cases})}
    return evidence


def path_rule_evidence(domain, level, actions, plan, seed=0):
    """Measure event, structural and observation coverage on an actual replay path."""
    import copy
    from .game_base import action_available, transition_outcome

    state = domain.initial_game(copy.deepcopy(level), seed)
    exposed = set(domain.exposed_rules(copy.deepcopy(level)))
    non_event = {key: spec for key, spec in plan.items() if spec.mode != "transition"}
    active = {key: spec for key, spec in non_event.items() if key in exposed}
    values = {key: {pointer: set() for pointer in spec.state_paths} for key, spec in active.items()}
    events = set()

    def observe(state):
        data = domain.serialize_state(state)
        for key, spec in active.items():
            for pointer in spec.state_paths:
                values[key][pointer].add(canonical(assertion_value(data, pointer, f"path/{key}")))

    observe(state)
    for action in actions:
        if not action_available(domain, state, action):
            raise ValueError("Witness uses unavailable or post-terminal action")
        before = domain.fingerprint(state)
        outcome = transition_outcome(domain, state, action)
        if domain.fingerprint(state) != before:
            raise ValueError("Witness transition mutated its input")
        events.update(outcome.events)
        state = outcome.state
        observe(state)
    covered = events - non_event.keys()
    for key, spec in active.items():
        if spec.mode == "invariant" or all(len(samples) >= 2 for samples in values[key].values()):
            covered.add(key)
    return {"won": domain.is_goal(state), "triggered_rules": sorted(events), "covered_rules": sorted(covered),
            "coverage_modes": {key: plan[key].mode for key in covered if key in plan}}
