"""Author four learning stages from the extracted rule package."""
import os
from pathlib import Path

from pipeline_new.common import read_json, write_json

work = Path(os.environ["WORK_ROOT"])
rule_root = Path(PIPELINE_CONTEXT["inputs"]["1"])
core = [rule["id"] for rule in read_json(rule_root / "core_rules.json")["rules"]
        if rule["scope"] == "logic"]
available = list(core)
stages = []


def add(identifier, objectives, new, review, constraints, rationale):
    available.extend(new)
    stages.append({"id": identifier, "objectives": objectives,
                   "prerequisites": [stages[-1]["id"]] if stages else [],
                   "new_rules": new, "review_rules": review, "available_rules": list(available),
                   "map_constraints": constraints, "rationale": rationale})


add("move-the-mean",
    ["Move an active handle and observe its body's integer-floor mean.",
     "Align the body to its keyed dock."],
    [], [], ["One group, one keyed dock, and a spare action margin.",
             "No pigment, palette-sensitive docks or hazards."],
    "The short rail makes a handle move without mean change easy to compare with a move that changes the mean.")
add("match-the-palette",
    ["Make the moving body contact pigment.", "Match every required positive color at the dock."],
    ["apply_pigment", "palette_dock"], [],
    ["Every successful path must consume pigment. A dock starts mismatched.",
     "One palette dock and no hazards. Include multi-slot or replacement paint variants."],
    "This isolates color preparation after the centroid is understood.")
add("recoil-with-paint",
    ["Observe which state changes a hazard reverts.", "Use one hazard contact to acquire persistent paint.",
     "Return to the safe side and align with the palette dock."],
    ["hazard_recoil"], ["apply_pigment", "palette_dock"],
    ["The unique needed pigment occupies a hazard column.",
     "The dock is on a safe column. Provide room to finish with fewer strikes than the limit."],
    "A single controlled recoil distinguishes the restored handle from the paint and resource costs that persist.")
add("coordinate-rails",
    ["Complete two live dock matches in the same state.",
     "Manage selection across group boundaries while retaining the first match."],
    ["simultaneous_docks"], ["apply_pigment", "palette_dock", "hazard_recoil"],
    ["Use two groups, one keyed dock and one palette dock. Both docks start unsatisfied.",
     "Require a single useful wash of pigment on hazard contact before safe docking."],
    "Independent rails test transfer from one group to two groups and combine all previously introduced mechanisms.")
write_json(work / "curriculum.json",
           {"schema_version": "pipeline-new/curriculum/v1", "game_id": "r11l", "stages": stages})

