"""Local web UI for discovering and playing supported pipeline campaigns."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from arcagi_pipeline.demo import SequenceAction, SequenceDomain, SyntheticLevel, SyntheticPlugin

WEB = Path(__file__).resolve().parent
SESSIONS = {}


class SequenceAdapter:
    """Adapt the existing Python demo domain to the web session contract."""
    def __init__(self, level):
        self.level = level
        self.domain = SequenceDomain(tuple(level["target_tokens"]))
        self.state = self.domain.initial_state()
        self.history = []

    def view(self):
        return {
            "type": "sequence", "level_id": self.level["level_id"],
            "tokens": list(self.state.tokens), "target": self.level["target_tokens"],
            "status": "Won" if self.domain.is_goal(self.state) else "Playing",
            "history": self.history,
            "actions": ([{"id": "append", "token": token, "label": token[-1].upper()}
                         for token in self.domain.alphabet] + [{"id": "commit", "label": "Submit"}])
                       if not self.state.committed else [],
        }

    def step(self, action):
        kind, token = action.get("id"), action.get("token", "")
        if self.state.committed:
            raise ValueError("The level is already complete.")
        if kind == "append":
            if token not in self.domain.alphabet:
                raise ValueError("Invalid symbol.")
            label = "Append " + token[-1].upper()
        elif kind == "commit" and token == "":
            label = "Submit"
        else:
            raise ValueError("Invalid action.")
        old = self.state
        self.state = self.domain.transition(self.state, SequenceAction(kind, token))
        self.history.append(label)
        if self.domain.is_goal(self.state):
            return "Correct sequence. Level complete!"
        if self.state == old:
            return "No change. Reset to try again." if kind == "commit" else "Sequence is full."
        return "Symbol added."


def discover(root):
    """Find supported campaign files under the configured root on every request."""
    games = []
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if not name.startswith(".") and name not in {"node_modules", "__pycache__"} and not (Path(current) / name).is_symlink()]
        if "generated_campaign.json" not in files:
            continue
        path = Path(current) / "generated_campaign.json"
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
            raw = resolved.read_bytes()
            data = json.loads(raw)
            levels = data["levels"]
            if data.get("game", {}).get("id") != "synthetic-two-level-demo" or not isinstance(levels, list) or not levels:
                continue
            plugin = SyntheticPlugin()
            checked = []
            for level in levels:
                target = level["target_tokens"]
                if not isinstance(level["level_id"], str) or not level["level_id"] or not isinstance(target, list) or not all(isinstance(t, str) for t in target):
                    raise ValueError("Invalid level")
                candidate = SyntheticLevel(level["level_id"], tuple(target))
                if plugin.validate_level(candidate):
                    raise ValueError("Invalid level")
                checked.append(level)
            if len({level["level_id"] for level in checked}) != len(checked):
                continue
            games.append({"id": str(resolved.relative_to(root)), "game_id": data["game"]["id"],
                          "revision": hashlib.sha256(raw).hexdigest(), "levels": checked})
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return sorted(games, key=lambda game: game["id"])


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        data = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/games":
            games = discover(self.server.games_root)
            self.send_json(200, {"games": [{"id": g["id"], "game_id": g["game_id"], "revision": g["revision"],
                                            "levels": [{"id": level["level_id"]} for level in g["levels"]]} for g in games]})
            return
        name = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css"}.get(self.path)
        if not name:
            self.send_error(404)
            return
        content = (WEB / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", {"html": "text/html", "js": "text/javascript", "css": "text/css"}[name.rsplit(".", 1)[-1]] + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        # Restrict browser-origin requests to this local server.
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in allowed or self.headers.get("Origin") != f"http://{host}" or self.headers.get("Content-Type") != "application/json":
            self.send_json(403, {"error": "Invalid origin."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 16384:
                raise ValueError("Invalid request size.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Invalid request.")
            if self.path == "/api/start":
                game = next((g for g in discover(self.server.games_root) if g["id"] == request.get("game_id")), None)
                if game is None:
                    raise ValueError("Campaign not found.")
                level = next((level for level in game["levels"] if level["level_id"] == request.get("level_id")), None)
                if level is None:
                    raise ValueError("Level not found.")
                session_id = uuid.uuid4().hex
                SESSIONS[session_id] = SequenceAdapter(level)
                self.send_json(200, {"session_id": session_id, "view": SESSIONS[session_id].view()})
            elif self.path == "/api/action":
                session = SESSIONS.get(request.get("session_id"))
                if session is None:
                    raise ValueError("Session not found. Start the level again.")
                action = request.get("action")
                if not isinstance(action, dict):
                    raise ValueError("Invalid action.")
                message = session.step(action)
                self.send_json(200, {"view": session.view(), "message": message})
            else:
                self.send_error(404)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Serve the local pipeline play UI.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--games-dir", type=Path, default=ROOT, help="Directory to scan for generated_campaign.json files.")
    args = parser.parse_args()
    root = args.games_dir.expanduser().resolve(strict=True)
    if not root.is_dir():
        parser.error("--games-dir must be a directory")
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    server.games_root = root
    print(f"Play UI: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"Scanning: {root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
