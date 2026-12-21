"""Publish verified sets in the local offline ARC Playground."""
from pathlib import Path
import sys
from string import Template

from verify_sets import (COUNTS, ROOT, bfs, course_folder, digest, file_hash, load_adapter, load_game,
                         load_module, native_replay, read_json, save, specifications)
from register_courses import CUSTOM, PIPELINE
from course_budgets import input_budget, playable_level


WRAPPER = Template('''"""Load a verified course using its accepted domain and renderer."""
import sys
from pathlib import Path
from arcengine import ARCBaseGame

pipeline = Path($pipeline)
if str(pipeline) not in sys.path:
    sys.path.insert(0, str(pipeline))
from pipeline_new.common import load_module, read_json

source = pipeline / $source
create_game = load_module(source / "stage2/game.py").create_game
create_adapter = load_module(source / "stage3/adapter.py").create_adapter
course = read_json(pipeline / ".local/visual-sets" / "$game" / "playable-$sid.json")

class $cls(ARCBaseGame):
    def __new__(cls, seed=0):
        adapter = create_adapter(create_game(), course["levels"], seed)
        adapter.set_level_input_limits(course["input_limits"])
        adapter._game_id = "$entry"
        return adapter
''')


def records(game):
    folder = ROOT / game
    source = course_folder(game)
    originals = read_json(source / "stage5/course.json")["levels"]
    retained = {digest(level): i for i, level in enumerate(originals, 1)}
    sets = read_json(folder / "sets.json")["sets"]
    if [course["id"] for course in sets] != ["a","b","c"]:
        raise ValueError(f"{game}: expected sets A, B, C")
    ctx = {"game_id": game, "stage": 7, "work": str(folder),
           "inputs": {str(i): str(source / f"stage{i}") for i in range(1, 7)},
           "require_search_actions": True}
    domain, adapter = load_game(ctx), load_adapter(ctx)
    _, _, protocol, _ = specifications(ctx)
    schema = read_json(source / "stage2/map_protocol.json")["map_schema"]
    optimizer_path = folder / "search.py"
    optimizer = load_module(optimizer_path) if optimizer_path.is_file() else None
    code = [Path(__file__).with_name("verify_sets.py"), source / "stage2/game.py",
            source / "stage3/adapter.py", source / "stage1/visual_assets.json"]
    if optimizer:
        code.append(optimizer_path)
    revision = digest([file_hash(path) for path in code])
    output = []
    found = []
    for course in sets:
        sid = course["id"]
        report = read_json(folder / f"verified-{sid}.json")
        if report["differing_pixels"] != [0, 0] or len(course["levels"]) != COUNTS[game]:
            raise ValueError(f"{game}/{sid}: reference or count mismatch")
        published, playable, evidence = [], [], []
        for level, row in zip(course["levels"], report["levels"], strict=True):
            key = digest(level)
            if (key != row["map_hash"] or row["id"] != level["id"] or not row["native_win"]
                    or not row["native_reset"] or len(row["actions"]) != row["bfs_steps"]):
                raise ValueError(f"{game}/{sid}: unverified map {level['id']}")
            tuned, before, after = playable_level(game, level, row["bfs_steps"], schema)
            if before != after:
                protocol.validate(tuned)
                if errors := domain.validate_level(tuned):
                    raise ValueError(f"{game}/{sid}/{row['id']}: {errors}")
                cache = folder / "checks" / (digest((revision, tuned)) + ".json")
                if not cache.exists():
                    actions, expanded = bfs(domain, tuned, optimizer)
                    hashes = native_replay(domain, adapter, tuned, actions)
                    save(cache, dict(id=row["id"], map_hash=digest(tuned), bfs_steps=len(actions),
                                     actions=actions, expanded=expanded, frame_hashes=hashes,
                                     native_win=True, native_reset=True))
                checked = read_json(cache)
                if (checked["map_hash"] != digest(tuned) or not checked["native_win"] or not checked["native_reset"]
                        or checked["bfs_steps"] != row["bfs_steps"]):
                    raise ValueError(f"{game}/{sid}/{row['id']}: budget changed the puzzle's verified solution depth")
            else:
                checked = row
            playable.append(tuned)
            evidence.append(checked)
            info = {"id": row["id"], "bfs_steps": checked["bfs_steps"],
                    "action_budget": input_budget(checked["bfs_steps"])}
            if key in retained:
                info["legacy_level"] = retained[key]
                found.append(retained[key])
            published.append(info)
        depths = [r["bfs_steps"] for r in published]
        if depths != sorted(depths) or len(set(depths)) < 3:
            raise ValueError(f"{game}/{sid}: nonprogressive set")
        entry = f"{game}-set{sid}"
        cls = game.capitalize()
        wrapper = WRAPPER.substitute(pipeline=repr(str(PIPELINE)), source=repr(source.relative_to(PIPELINE).as_posix()),
                                      game=game, cls=cls, sid=sid, entry=entry)
        meta = {"game_id": entry, "title": f"{game.upper()} {sid.upper()} · {course['title']}",
                "class_name": cls, "default_fps": 20, "baseline_actions": [],
                "local_dir": f"environment_files/custom/{game}/set{sid}",
                "course_set": {"game":game, "id":sid, "title":course["title"]}, "accepted_levels":published}
        package = dict(id=sid, levels=playable, verification=evidence,
                       input_limits=[level["action_budget"] for level in published])
        output.append((CUSTOM / game / ("set" + sid), game, meta, wrapper, folder / f"playable-{sid}.json", package))
    if sorted(found) != [1, 2, 3]:
        raise ValueError(f"{game}: expected each previous accepted map exactly once")
    return output


if __name__ == "__main__":
    entries = [record for game in sys.argv[1:] or COUNTS for record in records(game)]
    for folder, game, meta, wrapper, levels_path, package in entries:
        folder.mkdir(parents=True, exist_ok=True)
        save(levels_path, package)
        (folder / f"{game}.py").write_text(wrapper, encoding="utf8")
        save(folder / "metadata.json", meta)
    print(f"Registered {len(entries)} verified sets")
