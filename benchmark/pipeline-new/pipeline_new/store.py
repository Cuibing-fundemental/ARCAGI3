from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from .common import ROOT, canonical, file_hash, read_json, write_json


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, root: Path | None = None):
        self.root = (root or ROOT / ".local").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "workbench.sqlite3"
        with self.connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, project_id TEXT, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS heads(project_id TEXT, stage INTEGER, data TEXT NOT NULL,
                    PRIMARY KEY(project_id,stage));
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT, data TEXT NOT NULL);
            """)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.db, timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def project(self, project_id):
        with self.connect() as con:
            row = con.execute("SELECT data FROM projects WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise KeyError("Project not found")
        return json.loads(row[0])

    def projects(self):
        with self.connect() as con:
            return [json.loads(row[0]) for row in con.execute("SELECT data FROM projects ORDER BY rowid DESC")]

    def save_project(self, data):
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO projects VALUES (?,?)", (data["id"], canonical(data)))

    def task(self, task_id):
        with self.connect() as con:
            row = con.execute("SELECT data FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError("Task not found")
        return json.loads(row[0])

    def tasks(self, project_id):
        with self.connect() as con:
            return [json.loads(row[0]) for row in con.execute(
                "SELECT data FROM tasks WHERE project_id=? ORDER BY rowid DESC", (project_id,))]

    def save_task(self, data):
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO tasks VALUES (?,?,?)",
                        (data["id"], data["project_id"], canonical(data)))

    def update_task(self, task_id, **values):
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT data FROM tasks WHERE id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError("Task not found")
            data = json.loads(row[0])
            data.update(values)
            con.execute("UPDATE tasks SET data=? WHERE id=?", (canonical(data), task_id))
        return data

    def event(self, task_id, kind, **values):
        data = {"time": now(), "kind": kind, **values}
        with self.connect() as con:
            cursor = con.execute("INSERT INTO events(task_id,data) VALUES (?,?)", (task_id, canonical(data)))
        return {"id": cursor.lastrowid, **data}

    def events(self, task_id, after=0):
        with self.connect() as con:
            return [{"id": row[0], **json.loads(row[1])} for row in con.execute(
                "SELECT id,data FROM events WHERE task_id=? AND id>? ORDER BY id LIMIT 200", (task_id, after))]

    def heads(self, project_id):
        with self.connect() as con:
            return {str(row[0]): json.loads(row[1]) for row in con.execute(
                "SELECT stage,data FROM heads WHERE project_id=?", (project_id,))}

    def publish(self, project_id, stage, directory: Path, task_id, *, origin="agent"):
        manifest = {p.relative_to(directory).as_posix(): file_hash(p)
                    for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        record = {"stage": stage, "directory": str(directory), "task_id": task_id,
                  "published_at": now(), "status": "complete", "origin": origin, "hashes": manifest}
        with self.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            for row in con.execute("SELECT stage,data FROM heads WHERE project_id=? AND stage>?", (project_id, stage)).fetchall():
                old = json.loads(row[1]); old["status"] = "stale"
                con.execute("UPDATE heads SET data=? WHERE project_id=? AND stage=?", (canonical(old), project_id, row[0]))
            con.execute("INSERT OR REPLACE INTO heads VALUES (?,?,?)", (project_id, stage, canonical(record)))
        return record

    def input_directories(self, project_id, stage):
        heads = self.heads(project_id)
        paths = {}
        for number in range(1, stage):
            head = heads.get(str(number))
            if not head or head["status"] != "complete":
                raise ValueError(f"Stage {number} must be complete and current")
            directory = Path(head["directory"])
            for name, expected in head["hashes"].items():
                if file_hash(directory / name) != expected:
                    raise ValueError(f"Published stage {number} artifact was modified: {name}")
            paths[str(number)] = str(directory)
        return paths


def new_id():
    return uuid.uuid4().hex
