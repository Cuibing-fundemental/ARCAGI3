from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import zipfile
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
import httpx
from pydantic import Field, field_validator

from .agent import STAGE_NAMES, endpoint
from .common import ROOT, confined, file_hash, read_json, write_json
from .manager import Manager, TERMINAL, make_context
from .models import Budget, Record
from .processes import run_helper
from .secrets import Credentials
from .store import Store, new_id
from .actions import action_id, write_actions


class ProjectRequest(Record):
    reference_preview: bool = False
    name: str = "LS20 course"
    game_id: str = Field(default="ls20-9607627b", pattern=r"^[a-zA-Z0-9_.-]{1,80}$")
    source_path: str = ""


class ProfileRequest(Record):
    name: str
    base_url: str
    model: str
    api_key: str = ""
    profile_id: str | None = None


class TaskRequest(Record):
    stage: int = Field(ge=1, le=7)
    profiles: dict[str, str] = {}
    budget: Budget = Budget()
    continuous: bool = False
    review_feedback: str = Field(default="", max_length=20000)


class ResumeRequest(Record):
    budget: Budget | None = None


class RevisionRequest(Record):
    stage: int = Field(ge=1, le=5)
    name: str
    content: str = Field(max_length=2_000_000)


class PlayRequest(Record):
    variant: str = Field(pattern=r"^[ABC]$")
    actions: list[Annotated[int, Field(strict=True)]] = Field(default_factory=list, max_length=2000)

    @field_validator("actions")
    @classmethod
    def validate_actions(cls, actions):
        return [action_id(action) for action in actions]


def create_app(data_root: Path | None = None, *, testing=False, allow_remote_hosts=False):
    store = Store(data_root)
    credentials = Credentials(store.root)

    @asynccontextmanager
    async def lifespan(app):
        app.state.manager = Manager(store)
        yield
        app.state.manager.close()

    app = FastAPI(title="Pipeline New", lifespan=lifespan)
    app.state.store = store

    @app.middleware("http")
    async def protect_requests(request: Request, call_next):
        host = request.url.hostname
        allowed = {"localhost", "127.0.0.1", "::1"} | ({"testserver"} if testing else set())
        if not allow_remote_hosts and host not in allowed:
            return JSONResponse({"detail": "Local host required"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("x-workbench") != "1" or (origin and origin != str(request.base_url).rstrip("/")):
                return JSONResponse({"detail": "Same-origin workbench request required"}, status_code=403)
            if int(request.headers.get("content-length", "0")) > 3_000_000:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(ValueError)
    async def bad_request(request, exc):
        return JSONResponse({"detail": credentials.redact(str(exc))[-16000:]}, status_code=400)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # FastAPI normally echoes rejected input values, which can contain a key.
        errors = [{"location": list(row["loc"]), "message": row["msg"]} for row in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "Resource not found"}, status_code=404)

    @app.exception_handler(FileNotFoundError)
    async def missing_file(request, exc):
        return JSONResponse({"detail": "Requested file or directory does not exist"}, status_code=404)

    @app.get("/api/meta")
    def meta():
        return {"stages": STAGE_NAMES, "default_source": str(ROOT / "examples" / "ls20" / "source"),
                "default_budget": Budget().model_dump(), "budget_constraints": Budget.model_json_schema()["properties"],
                "credential_storage": "local_plaintext_owner_only",
                "data_root": str(store.root), "version": "0.1.0"}

    @app.get("/api/profiles")
    def profiles():
        return credentials.list()

    @app.post("/api/profiles")
    def save_profile(body: ProfileRequest):
        with app.state.manager.lock:
            return credentials.save(**body.model_dump())

    @app.delete("/api/profiles/{profile_id}")
    def delete_profile(profile_id: str):
        with app.state.manager.lock:
            credentials.delete(profile_id)
        return {"deleted": True}

    @app.post("/api/profiles/{profile_id}/test")
    def test_profile(profile_id: str):
        profile = credentials.get(profile_id)
        try:
            with httpx.Client(timeout=30, trust_env=False, follow_redirects=False) as client:
                response = client.post(endpoint(profile["base_url"]), headers={"Authorization": "Bearer " + profile["api_key"]},
                    json={"model": profile["model"], "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16})
            if response.status_code >= 400:
                raise ValueError(f"API connection test returned HTTP {response.status_code}")
            payload = response.json()
            if not payload.get("choices"):
                raise ValueError("API response has no choices")
            return {"status": "passed", "usage": payload.get("usage", {})}
        except httpx.HTTPError as exc:
            raise ValueError("API connection test failed: " + type(exc).__name__) from None

    @app.get("/api/projects")
    def projects():
        return store.projects()

    @app.post("/api/projects")
    def create_project(body: ProjectRequest):
        return app.state.manager.create_project(body.name, body.game_id,
            body.source_path or str(ROOT / "examples" / "ls20" / "source"), reference_preview=body.reference_preview)

    @app.get("/api/projects/{project_id}")
    def project(project_id: str):
        return {**store.project(project_id), "heads": store.heads(project_id), "tasks": store.tasks(project_id)}

    @app.post("/api/projects/{project_id}/tasks")
    def start_task(project_id: str, body: TaskRequest):
        return app.state.manager.start(project_id, body.stage, body.profiles, body.budget.model_dump(), body.continuous,
                                       body.review_feedback)

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str):
        return store.task(task_id)

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str):
        return app.state.manager.cancel(task_id)

    @app.post("/api/tasks/{task_id}/resume")
    def resume_task(task_id: str, body: ResumeRequest):
        return app.state.manager.resume(task_id, body.budget.model_dump() if body.budget else None)

    @app.get("/api/tasks/{task_id}/events")
    async def events(task_id: str, request: Request, after: int = 0):
        store.task(task_id)
        after = max(after, int(request.headers.get("last-event-id", "0")))
        async def stream():
            cursor = after
            while not await request.is_disconnected():
                rows = store.events(task_id, cursor)
                for row in rows:
                    cursor = row["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(row, ensure_ascii=True)}\n\n"
                if store.task(task_id)["status"] in TERMINAL and len(rows) < 200:
                    yield "event: done\ndata: {}\n\n"
                    break
                if not rows:
                    yield ": heartbeat\n\n"
                    await asyncio.sleep(0.5)
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/api/projects/{project_id}/artifacts")
    def list_artifacts(project_id: str):
        return [{"stage": int(stage), "status": head["status"], "name": name}
                for stage, head in store.heads(project_id).items() for name in head["hashes"]]

    @app.get("/api/projects/{project_id}/artifact")
    def artifact(project_id: str, stage: int, name: str):
        head = store.heads(project_id).get(str(stage))
        if not head or name not in head["hashes"]:
            raise KeyError("Artifact not found")
        path = confined(Path(head["directory"]), name, existing=True)
        if file_hash(path) != head["hashes"][name]:
            raise ValueError("Published artifact hash changed")
        return FileResponse(path, filename=path.name)

    @app.get("/api/tasks/{task_id}/artifacts")
    def attempt_artifacts(task_id: str):
        task = store.task(task_id)
        return [{"attempt": index, "stage": attempt["stage"], "files": [p.relative_to(Path(attempt["directory"]) / "work").as_posix()
                  for p in (Path(attempt["directory"]) / "work").rglob("*") if p.is_file() and "__pycache__" not in p.parts]}
                for index, attempt in enumerate(task["attempts"])]

    @app.get("/api/tasks/{task_id}/artifact")
    def attempt_artifact(task_id: str, attempt: int, name: str):
        task = store.task(task_id)
        if attempt < 0 or attempt >= len(task["attempts"]):
            raise ValueError("Unknown attempt")
        root = Path(task["attempts"][attempt]["directory"]) / "work"
        path = confined(root, name, existing=True)
        return FileResponse(path, filename=path.name)

    @app.post("/api/projects/{project_id}/revision")
    def revise(project_id: str, body: RevisionRequest):
        return app.state.manager.revise(project_id, body.stage, body.name, body.content)

    @app.post("/api/projects/{project_id}/play")
    def play(project_id: str, body: PlayRequest):
        project = store.project(project_id)
        ctx = make_context(store, project, 6, store.root / "preview", Budget().model_dump())
        context = store.root / "previews" / (new_id() + ".json")
        path_file = context.with_suffix(".bin")
        write_actions(path_file, body.actions)
        ctx.update(variant=body.variant, actions_file=str(path_file), action_count=len(body.actions))
        write_json(context, ctx)
        run_helper("play", context, timeout=30)
        return read_json(context.with_suffix(".result.json"))

    @app.get("/api/projects/{project_id}/export")
    def export(project_id: str):
        project = store.project(project_id)
        heads = store.heads(project_id)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
            summary = {"game_id": project["game_id"], "source_digest": project["source_digest"],
                       "stage_status": {number: head["status"] for number, head in heads.items()}}
            bundle.writestr("manifest.json", json.dumps(summary, indent=2))
            for stage, head in heads.items():
                for name in head["hashes"]:
                    path = confined(Path(head["directory"]), name, existing=True)
                    if file_hash(path) != head["hashes"][name]:
                        raise ValueError("Published artifact hash changed")
                    raw = path.read_bytes()
                    if credentials.redact(raw.decode("utf-8", errors="replace")) != raw.decode("utf-8", errors="replace"):
                        raise ValueError("Export contains a configured credential")
                    bundle.writestr(f"stage{stage}/{name}", raw)
            # Generated artifacts and the generic ARC runtime are self-contained.
            for path in (ROOT / "vendor" / "arcengine").rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    bundle.write(path, "vendor/arcengine/" + path.relative_to(ROOT / "vendor" / "arcengine").as_posix())
        return Response(buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="pipeline-course.zip"'})

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app
