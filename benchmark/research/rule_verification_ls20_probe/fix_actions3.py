"""Add 'actions' to triggered_rules where player_movement is triggered, but not for unused actions."""
import json
from pathlib import Path

work_root = WORK_ROOT

with open(work_root / "rule_cases.json") as f:
    data = json.load(f)

for case in data["cases"]:
    for i, exp in enumerate(case["expectations"]):
        if i == 0:
            continue
        triggered = exp.get("triggered_rules", [])
        # Add "actions" where player_movement is triggered
        if "player_movement" in triggered and "actions" not in triggered:
            triggered.append("actions")
            triggered.sort()

with open(work_root / "rule_cases.json", "w") as f:
    json.dump(data, f, indent=2)

print("Added 'actions' to movement-action triggered_rules")