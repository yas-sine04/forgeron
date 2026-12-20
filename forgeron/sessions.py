"""Sauvegarde et reprise des sessions (historique de conversation par projet)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .config import data_dir


@dataclass
class SessionInfo:
    id: str
    path: Path
    workspace: str
    model: str
    updated: float
    title: str
    n_messages: int


def sessions_dir() -> Path:
    d = data_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def save_session(session_id: str, data: dict) -> Path:
    path = sessions_dir() / f"{session_id}.json"
    data = dict(data, id=session_id, updated=time.time())
    if "title" not in data:
        first_user = next((m["content"] for m in data.get("messages", []) if m["role"] == "user"), "")
        data["title"] = first_user.strip().splitlines()[0][:80] if first_user.strip() else "(vide)"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def load_session(session_id: str) -> dict:
    path = sessions_dir() / f"{session_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Session introuvable : {session_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_sessions(workspace: Path | None = None, limit: int = 20) -> list[SessionInfo]:
    out: list[SessionInfo] = []
    for path in sorted(sessions_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if workspace is not None and data.get("workspace") != str(workspace.resolve()):
            continue
        out.append(
            SessionInfo(
                id=path.stem,
                path=path,
                workspace=data.get("workspace", "?"),
                model=data.get("model", "?"),
                updated=data.get("updated", path.stat().st_mtime),
                title=data.get("title", ""),
                n_messages=len(data.get("messages", [])),
            )
        )
        if len(out) >= limit:
            break
    return out
