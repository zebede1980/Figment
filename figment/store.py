"""Projects on disk: data/<project id>/project.json plus one file per asset."""
import json
import re
import secrets
import time
from pathlib import Path

ID = re.compile(r"[0-9a-f]{12}")


class NotFound(Exception):
    pass


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _dir(self, pid: str) -> Path:
        if not ID.fullmatch(pid):
            raise NotFound("No such project.")
        return self.root / pid

    def list(self) -> list[dict]:
        found = []
        for f in self.root.glob("*/project.json"):
            p = json.loads(f.read_text(encoding="utf8"))
            found.append({"id": p["id"], "name": p["name"], "created": p["created"], "assets": len(p["assets"])})
        return sorted(found, key=lambda p: -p["created"])

    def create(self, name: str) -> dict:
        p = {"id": secrets.token_hex(6), "name": name.strip()[:80] or "Untitled", "created": time.time(), "assets": []}
        self._dir(p["id"]).mkdir()
        self._save(p)
        return p

    def get(self, pid: str) -> dict:
        f = self._dir(pid) / "project.json"
        if not f.exists():
            raise NotFound("No such project.")
        return json.loads(f.read_text(encoding="utf8"))

    def _save(self, p: dict):
        f = self._dir(p["id"]) / "project.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(p, indent=1), encoding="utf8")
        tmp.replace(f)

    def add(self, pid: str, kind: str, data: bytes, ext: str, op: str, parent: str | None = None, **info) -> dict:
        p = self.get(pid)
        a = {"id": secrets.token_hex(6), "kind": kind, "op": op, "parent": parent, "created": time.time(), "info": info}
        a["file"] = a["id"] + ext
        (self._dir(pid) / a["file"]).write_bytes(data)
        p["assets"].append(a)
        self._save(p)
        return a

    def asset(self, pid: str, aid: str) -> dict:
        for a in self.get(pid)["assets"]:
            if a["id"] == aid:
                return a
        raise NotFound("No such picture or model.")

    def put_extra(self, pid: str, aid: str, data) -> None:
        """Data that belongs to an asset but is too big for project.json."""
        self.asset(pid, aid)
        (self._dir(pid) / f"{aid}.extra.json").write_text(json.dumps(data), encoding="utf8")

    def extra(self, pid: str, aid: str):
        self.asset(pid, aid)
        f = self._dir(pid) / f"{aid}.extra.json"
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else None

    def side_file(self, pid: str, aid: str, name: str) -> Path:
        """A file kept next to an asset, such as a model's own texture."""
        self.asset(pid, aid)
        if not re.fullmatch(r"[a-z]+\.[a-z]+", name):
            raise ValueError(name)
        return self._dir(pid) / f"{aid}.{name}"

    def path(self, pid: str, aid: str) -> Path:
        return self._dir(pid) / self.asset(pid, aid)["file"]
