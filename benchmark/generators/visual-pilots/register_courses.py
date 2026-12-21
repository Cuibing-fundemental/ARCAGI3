"""Register verified multi-level courses in the local Kaggle Playground."""
import argparse
import json
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parents[1]
CUSTOM = PIPELINE.parent / "Kaggle-Starter/environment_files/custom"
PILOTS = ("r11l", "ar25", "cd82", "vc33")
PREVIOUS = {game: game + "-visualpilot" for game in PILOTS}
PREVIOUS.update(ls20="ls20-unit1", tr87="tr87-custom")
GAMES = ("cn04", "sk48", "sb26", "ft09", "s5i5", "lp85", "sp80", *PREVIOUS)


def course_folder(game):
    base = ROOT.parent / "visual-courses" if game in PREVIOUS else ROOT
    return base / game

WRAPPER = Template('''"""Native ARC registration for the local $game course."""
import sys
from pathlib import Path

from arcengine import ARCBaseGame

pipeline = Path($pipeline)
if str(pipeline) not in sys.path:
    sys.path.insert(0, str(pipeline))
from pipeline_new.common import load_module, read_json

course = pipeline / $course_path
create_game = load_module(course / "stage2/game.py").create_game
create_adapter = load_module(course / "stage3/adapter.py").create_adapter
levels = read_json(course / "stage5/course.json")["levels"]


class $cls(ARCBaseGame):
    def __new__(cls, seed=0):
        adapter = create_adapter(create_game(), levels, seed)
        adapter._game_id = "$game-visualcourse"
        return adapter
''')


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validated(game):
    folder = course_folder(game)
    for stage in (1, 2, 3):
        check = read(folder / f"stage{stage}/check_result.json")
        if check["status"] != "passed":
            raise ValueError(f"{game}: stage {stage} did not pass")
    if check.get("differing_pixels") != [0, 0] or not check.get("region_changed_pixels"):
        raise ValueError(f"{game}: missing two-frame visual acceptance")
    course = read(folder / "stage5/course.json")
    levels = course["levels"]
    if game in PILOTS and levels[0] != read(ROOT / game / "stage5/level.json"):
        raise ValueError(f"{game}: retained first map differs from its accepted pilot")
    replay = read(folder / "stage7/replay_results.json")["levels"]
    if len(levels) != 3 or len(replay) != 3 or len({level["id"] for level in levels}) != 3:
        raise ValueError(f"{game}: expected three distinct playable maps and verified replays")
    lengths = []
    for level, row in zip(levels, replay, strict=True):
        frames = row["frames"]
        if row["id"] != level["id"] or frames[-1]["engine_state"] != "WIN":
            raise ValueError(f"{game}: invalid winning replay for {level['id']}")
        lengths.append(len(frames) - 1)
    if not 0 < lengths[0] < lengths[1] < lengths[2]:
        raise ValueError(f"{game}: solution depths are not progressive: {lengths}")
    return course, lengths


def register(game):
    course, lengths = validated(game)
    folder = CUSTOM / game / "visualcourse"
    folder.mkdir(parents=True, exist_ok=True)
    cls = game.capitalize()
    wrapper = WRAPPER.substitute(game=game, cls=cls, pipeline=repr(str(PIPELINE)),
                                course_path=repr(course_folder(game).relative_to(PIPELINE).as_posix()))
    (folder / f"{game}.py").write_text(wrapper, encoding="utf-8")
    title = course["title"]
    if not title.upper().startswith(game.upper()):
        title = f"{game.upper()} · {title}"
    meta = {"game_id": f"{game}-visualcourse", "title": title,
            "class_name": cls, "default_fps": 20, "baseline_actions": [],
            "accepted_levels": [{"id": level["id"], "bfs_steps": depth}
                                for level, depth in zip(course["levels"], lengths, strict=True)],
            "local_dir": f"environment_files/custom/{game}/visualcourse"}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{game}: {course['title']} {lengths}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="*", default=list(GAMES))
    for game in parser.parse_args().games:
        if game not in GAMES:
            parser.error(f"Unknown course: {game}")
        register(game)
