"""Hash-bound publication certificates, verified by replay rather than trusted JSON."""
from pathlib import Path

from .actions import read_actions
from .common import confined, digest, file_hash, read_json, write_json
from .models import RuleCases
from .rule_verification import verification_plan, path_rule_evidence
from .validation import artifact, specifications


def binding(ctx):
    files = [(1, "core_rules.json"), (1, "additional_rules.json"), (2, "game.py"),
             (2, "map_protocol.json"), (2, "rule_cases.json"), (4, "curriculum.json"), (5, "campaigns.json")]
    dependencies = ["game_base", "rule_verification"]
    if ctx.get("require_search_actions"):
        dependencies.append("actions")
    return digest({**{f"{stage}/{name}": file_hash(artifact(ctx, stage, name)) for stage, name in files},
                   **{name: file_hash(Path(__file__).with_name(name + ".py")) for name in dependencies}})


def verify_witnesses(ctx, domain, package, *, issue=False):
    work = Path(ctx["work"])
    proof = work / "solution_certificate.json"
    if not issue:
        if not proof.is_file():
            raise ValueError("Stage 5 publication requires solution_certificate.json. Run probe_search.")
        certificate = read_json(proof)
        if certificate.get("input_digest") != binding(ctx):
            raise ValueError("Solution certificate is stale: game, rules, protocol, curriculum or maps changed. Run probe_search again.")
    searches = read_json(work / "search_results.json")["results"]
    rows = {row["level_id"]: row for row in searches}
    if len(rows) != len(searches) or set(rows) != {entry.map["id"] for entry in package.levels}:
        raise ValueError("Solution witnesses must cover every campaign map exactly once")
    rules = specifications(ctx)[3]
    plan = verification_plan(RuleCases.model_validate(read_json(artifact(ctx, 2, "rule_cases.json"))), rules)
    paths = {}
    for entry in package.levels:
        row = rows[entry.map["id"]]
        if row.get("status") != "candidate" or not row.get("actions_file"):
            raise ValueError(f"Unverified map {entry.map['id']}: {row.get('reason')}; unknown is pending, not unsolvable")
        path = confined(work, row["actions_file"], existing=True)
        actions = read_actions(path, row["action_count"])
        evidence = path_rule_evidence(domain, entry.map, actions, plan, package.seed)
        missing = set(entry.required_rules) - set(evidence["covered_rules"])
        if not evidence["won"] or missing:
            raise ValueError(f"Witness must win and cover teaching rules: {entry.map['id']}; missing={sorted(missing)}")
        paths[row["actions_file"]] = file_hash(path)
    certificate = {"schema_version": "pipeline-new/solution-certificate/v1", "input_digest": binding(ctx),
                   "paths": paths, "levels": len(package.levels)}
    if issue:
        write_json(proof, certificate)
    elif read_json(proof) != certificate:
        raise ValueError("Solution certificate path hashes changed; rerun probe_search")
    return certificate
