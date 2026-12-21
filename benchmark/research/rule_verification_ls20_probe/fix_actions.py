"""Add 'actions' to triggered_rules in all case expectations where player_movement is triggered."""
import json
from pathlib import Path

work_root = WORK_ROOT

with open(work_root / "rule_cases.json") as f:
    data = json.load(f)

# Add "actions" to triggered_rules for every non-initial expectation that has player_movement
for case in data["cases"]:
    for i, exp in enumerate(case["expectations"]):
        if i == 0:
            continue  # Skip initial state
        triggered = exp.get("triggered_rules", [])
        if "player_movement" in triggered and "actions" not in triggered:
            triggered.append("actions")
            triggered.sort()
        elif "actions" not in triggered and len(triggered) == 0 and case["id"] == "unused-action":
            # For unused-action, action 5 should trigger "actions"
            triggered.append("actions")

with open(work_root / "rule_cases.json", "w") as f:
    json.dump(data, f, indent=2)

print("Fixed all triggered_rules to include 'actions'")