"""Extract source level budgets and semantic entity counts without storing layouts."""
import ast
import json
from collections import Counter

tree = ast.parse(next(SOURCE_ROOT.glob("ar25.py")).read_text(encoding="utf-8"))
def assigned(name):
    return next(item.value for item in tree.body if isinstance(item, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == name for target in item.targets))

sprites = assigned("sprites")
tags = {ast.literal_eval(key): ast.literal_eval(next((arg.value for arg in call.keywords if arg.arg == "tags"),
                                                       ast.List(elts=[])))
        for key, call in zip(sprites.keys, sprites.values)}
roles = {
    "0006lxjtqggkmi": "piece", "0003uqrdzdofso": "axis", "0001sruqbuvukh": "goal",
    "0056icpryeujyf": "fixed", "0054kgxrvfihgm": "vertical_axis",
    "0002nuguepuujf": "horizontal_axis", "0038pnuzypawco": "vertical_only",
    "reflect_horizontal_only": "horizontal_only", "0040bwgtiqvhtu": "vertical_distance_rotator",
    "0044qlxgcpzowy": "horizontal_distance_rotator",
}
maps = []
for index, level in enumerate(assigned("levels").elts, 1):
    fields = {arg.arg: arg.value for arg in level.keywords}
    counts = Counter()
    for entry in fields["sprites"].elts:
        while isinstance(entry, ast.Call):
            entry = entry.func.value
        counts.update(roles[tag] for tag in tags[ast.literal_eval(entry.slice)] if tag in roles)
    width, height = ast.literal_eval(fields["grid_size"])
    budget = ast.literal_eval(fields["data"])["StepCounter"]
    maps.append({"id": f"source-{index}", "width": width, "height": height, "entities": [],
                 "initial": {"action_budget": budget}, "rule_ids": ["translate", "action_budget", "cover_goals"],
                 "goals": [{"type": "cover_all_goal_cells", "count": counts["goal"]}],
                 "data": {"role_counts": dict(counts), "layout_included": False}})
package = {"schema_version": "pipeline-new/maps/v1", "game_id": "ar25", "maps": maps,
           "assets": {}, "entity_types": {}}
(WORK_ROOT / "maps.json").write_text(json.dumps(package, indent=2) + "\n", encoding="utf-8")