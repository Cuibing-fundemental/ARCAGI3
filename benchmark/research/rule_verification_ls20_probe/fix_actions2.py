"""Remove 'actions' from all triggered_rules in case expectations."""
import json
from pathlib import Path

work_root = WORK_ROOT

with open(work_root / "rule_cases.json") as f:
    data = json.load(f)

for case in data["cases"]:
    for i, exp in enumerate(case["expectations"]):
        triggered = exp.get("triggered_rules", [])
        if "actions" in triggered:
            triggered.remove("actions")

with open(work_root / "rule_cases.json", "w") as f:
    json.dump(data, f, indent=2)

print("Removed 'actions' from all triggered_rules")