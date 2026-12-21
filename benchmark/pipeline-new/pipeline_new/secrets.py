"""Local plaintext credentials, owner access, no secrets in API responses."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from urllib.parse import urlparse

from .common import read_json, write_json
from .store import new_id


class Credentials:
    def __init__(self, root: Path):
        self.path = root / "credentials.json"

    def _read(self):
        return read_json(self.path) if self.path.exists() else {}

    def list(self):
        return [{k: v for k, v in row.items() if k != "api_key"} | {"has_key": bool(row["api_key"])}
                for row in self._read().values()]

    def get(self, profile_id):
        data = self._read()
        if profile_id not in data:
            raise ValueError("API profile not found")
        return data[profile_id]

    def save(self, *, name, base_url, model, api_key="", profile_id=None):
        base_url = base_url.strip()
        try:
            url = urlparse(base_url)
            valid_host = bool(url.hostname)
            port = url.port
        except ValueError:
            raise ValueError("API base URL is malformed") from None
        if url.scheme not in {"http", "https"} or not valid_host:
            raise ValueError("API URL must use http:// or https:// and include a host")
        if url.username is not None or url.password is not None:
            raise ValueError("API credentials must be entered in the API key field, not in the URL")
        if url.query or url.fragment:
            raise ValueError("API base URL must not include a query string or fragment")
        if not name.strip() or not model.strip():
            raise ValueError("Profile name and model are required")
        data = self._read()
        profile_id = profile_id or new_id()
        old = data.get(profile_id, {})
        secret = api_key or old.get("api_key", "")
        if not secret.strip():
            raise ValueError("API key is required")
        data[profile_id] = {"id": profile_id, "name": name, "base_url": base_url.rstrip("/"), "model": model, "api_key": secret}
        write_json(self.path, data)
        self._restrict()
        return next(row for row in self.list() if row["id"] == profile_id)

    def _restrict(self):
        if os.name == "nt":
            # UNC Linux files expose POSIX permissions through WSL; avoid changing
            # ACLs on a filesystem that cannot represent Windows ACL inheritance.
            if str(self.path).startswith("\\\\wsl"):
                linux_path = "/" + "/".join(self.path.parts[1:])
                # chmod below is the portable best effort for WSL-hosted paths.
                os.chmod(self.path, 0o600)
            else:
                identity = subprocess.run(["whoami"], capture_output=True, text=True, check=True).stdout.strip()
                subprocess.run(["icacls", str(self.path), "/inheritance:r", "/grant:r", identity + ":F"],
                               capture_output=True, check=True)
        else:
            self.path.chmod(0o600)

    def delete(self, profile_id):
        data = self._read()
        data.pop(profile_id, None)
        write_json(self.path, data)
        self._restrict()

    def redact(self, value: str) -> str:
        for row in self._read().values():
            if row.get("api_key"):
                value = value.replace(row["api_key"], "[REDACTED]")
        return value
