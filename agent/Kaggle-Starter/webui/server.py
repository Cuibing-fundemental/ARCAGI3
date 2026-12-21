"""Serve the downloaded ARC games on the local machine."""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from arc_agi import Arcade, OperationMode
from arcengine import GameAction
from arc_agi.local_wrapper import _game_class_cache, _game_class_cache_lock

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
arcade = Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(PROJECT / "environment_files"))
sessions = {}
lock = threading.RLock()
MAX_SESSIONS = 50
SESSION_IDLE_SECONDS = 180


def expire_sessions(now):
    for token, (_, last_active) in list(sessions.items()):
        if now - last_active >= SESSION_IDLE_SECONDS:
            del sessions[token]


def cleanup_sessions(stop):
    while not stop.wait(5):
        with lock:
            expire_sessions(time.monotonic())


def encode(frame, game):
    if frame is None or not frame.frame:
        raise ValueError("The game did not return a frame.")
    return {"game_id": frame.game_id, "state": frame.state.value,
            "level": game.level_index + 1, "level_count": len(game._levels),
            "levels_completed": frame.levels_completed, "win_levels": frame.win_levels,
            "available_actions": frame.available_actions,
            "frame": frame.frame[-1].tolist()}


def select_level(env, index):
    game = env._game
    game.set_level(index)
    frame = copy.copy(env._last_response)
    frame.frame = [game.camera.render(game.current_level.get_sprites())]
    frame.available_actions = list(game._available_actions)
    frame.state = game._state
    frame.levels_completed = game._score
    env._last_response = frame
    return frame


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/games":
            games = []
            environments_root = PROJECT / "environment_files"
            for env in arcade.get_environments():
                if not env.local_dir:
                    continue
                try:
                    relative = Path(env.local_dir).resolve().relative_to(environments_root.resolve())
                    category = relative.parts[0] if relative.parts else "other"
                except ValueError:
                    category = "other"
                if category not in ("official", "custom"):
                    category = "other"
                entry = {"id": env.game_id, "title": env.title or env.game_id, "category": category}
                if category == "custom":
                    try:
                        metadata = json.loads((Path(env.local_dir) / "metadata.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        metadata = {}
                    if metadata.get("accepted_levels"):
                        entry["accepted_levels"] = metadata["accepted_levels"]
                    if metadata.get("course_set"):
                        entry["course_set"] = metadata["course_set"]
                games.append(entry)
            self.respond(200, sorted(games, key=lambda g: (g["category"], g["id"])))
        else:
            self.respond(404, {"error": "Not found."})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 4096:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(length))
            with lock:
                expire_sessions(time.monotonic())
                if self.path == "/api/start":
                    old = data.get("session")
                    if old not in sessions and len(sessions) >= MAX_SESSIONS:
                        self.respond(503, {"error": "Server is full. Please try again later."})
                        return
                    game_id = data.get("game_id")
                    if game_id not in {e.game_id for e in arcade.get_environments() if e.local_dir}:
                        raise ValueError("Unknown game.")
                    if data.get("reload") is True:
                        importlib.invalidate_caches()
                        with _game_class_cache_lock:
                            _game_class_cache.clear()
                    env = arcade.make(game_id)
                    if env is None:
                        raise ValueError("Could not load the game.")
                    game = env._game
                    if game is None:
                        raise ValueError("Could not load the game.")
                    level = data.get("level", 1)
                    if type(level) is not int or not 1 <= level <= len(game._levels):
                        raise ValueError("Invalid level.")
                    if level != 1:
                        select_level(env, level - 1)
                    result = encode(env._last_response, game)
                    token = uuid.uuid4().hex
                    if old in sessions:
                        del sessions[old]
                    sessions[token] = (env, time.monotonic())
                    result["session"] = token
                elif self.path == "/api/action":
                    token = data.get("session")
                    session = sessions.get(token)
                    if session is None:
                        raise ValueError("Session expired. Start the game again.")
                    env, _ = session
                    action = data.get("action")
                    if type(action) is not int or action not in range(8):
                        raise ValueError("Invalid action.")
                    if action and action not in env._last_response.available_actions:
                        raise ValueError("This action is not available.")
                    payload = {}
                    if action == 6:
                        x, y = data.get("x"), data.get("y")
                        if type(x) is not int or type(y) is not int or not (0 <= x < 64 and 0 <= y < 64):
                            raise ValueError("Invalid click coordinates.")
                        payload = {"x": x, "y": y}
                    frame = env.reset() if action == 0 else env.step(GameAction.from_id(action), payload)
                    if getattr(env._game, "pending_advance", False):
                        frame = select_level(env, env._game.level_index + 1)
                    result = encode(frame, env._game)
                    sessions[token] = (env, time.monotonic())
                else:
                    self.respond(404, {"error": "Not found."})
                    return
            self.respond(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.respond(400, {"error": str(exc)})
        except Exception:
            logging.exception("Request failed")
            self.respond(500, {"error": "The game encountered an error. Check the server log."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    stop_cleanup = threading.Event()
    threading.Thread(target=cleanup_sessions, args=(stop_cleanup,), daemon=True).start()
    print(f"ARC Playground is running at http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_cleanup.set()
        server.server_close()


if __name__ == "__main__":
    main()
