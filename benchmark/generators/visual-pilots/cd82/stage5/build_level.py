"""Author the new Folded Ribbon target with the validated press-room layout."""
from pathlib import Path

from pipeline_new.common import file_hash, read_json, write_json

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
INKS = {"white": 0, "purple": 15, "blue": 9}


def folded_ribbon(x, y):
    if y < 3 and 3 <= x < 7:
        return INKS["purple"]
    if y <= x:
        return INKS["blue"]
    return INKS["purple"] if y < 5 else INKS["white"]


def main():
    calibration = read_json(PILOT / "stage3" / "check_result.json")
    if calibration["status"] != "passed" or calibration["differing_pixels"] != [0, 0]:
        raise ValueError("Complete native visual calibration before authoring the original level.")
    reference = read_json(PILOT / "stage2" / "visual_probe_map.json")
    level = {**reference, "id": "folded-ribbon", "detail_enabled": True}
    level["swatches"] = [*reference["swatches"], {"position": [47, 2], "color": INKS["blue"]}]
    level["target"] = [folded_ribbon(x, y) for y in range(10) for x in range(10)]
    if any(level["target"] == [color for row in original["goals"][0]["target"] for color in row]
           for original in read_json(PILOT / "stage1" / "maps.json")["maps"]):
        raise ValueError("The original level's target duplicates an existing source target.")
    write_json(HERE / "level.json", level)
    write_json(HERE / "design_provenance.json", {
        "game_id": "cd82", "level_id": level["id"], "distinct_from_all_source_targets": True,
        "calibrated_renderer_sha256": file_hash(PILOT / "stage3" / "adapter.py"),
    })


if __name__ == "__main__":
    main()
