"""Points de restauration : chaque modification de fichier est annulable (/undo)."""

from __future__ import annotations

import difflib
from pathlib import Path


class CheckpointManager:
    def __init__(self) -> None:
        # Une entrée par tour utilisateur : {chemin: contenu original (None = n'existait pas)}
        self.turns: list[tuple[str, dict[Path, bytes | None]]] = []
        self.session_originals: dict[Path, bytes | None] = {}

    def begin_turn(self, label: str = "") -> None:
        self.turns.append((label, {}))

    def record(self, path: Path) -> None:
        """À appeler AVANT de modifier `path`."""
        path = path.resolve()
        if not self.turns:
            self.begin_turn()
        snapshot = path.read_bytes() if path.is_file() else None
        turn = self.turns[-1][1]
        turn.setdefault(path, snapshot)
        self.session_originals.setdefault(path, snapshot)

    def has_changes(self) -> bool:
        return any(changes for _, changes in self.turns)

    def undo(self) -> list[str]:
        """Annule le dernier tour ayant modifié des fichiers. Renvoie la liste des actions."""
        while self.turns:
            label, changes = self.turns.pop()
            if not changes:
                continue
            actions = []
            for path, original in changes.items():
                if original is None:
                    if path.exists():
                        path.unlink()
                    actions.append(f"supprimé (créé par l'agent) : {path}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(original)
                    actions.append(f"restauré : {path}")
                if self.session_originals.get(path) == original and not self._touched_elsewhere(path):
                    self.session_originals.pop(path, None)
            return actions
        return []

    def _touched_elsewhere(self, path: Path) -> bool:
        return any(path in changes for _, changes in self.turns)

    def changed_files(self) -> list[Path]:
        return sorted(self.session_originals)

    def session_diff(self, workspace: Path) -> str:
        chunks = []
        for path, original in sorted(self.session_originals.items()):
            current = path.read_bytes() if path.is_file() else None
            if current == original:
                continue
            try:
                rel = str(path.relative_to(workspace.resolve()))
            except ValueError:
                rel = str(path)
            a = (original or b"").decode("utf-8", "replace").splitlines(keepends=True)
            b = (current or b"").decode("utf-8", "replace").splitlines(keepends=True)
            chunks.append(
                "".join(
                    difflib.unified_diff(
                        a, b,
                        fromfile="/dev/null" if original is None else f"a/{rel}",
                        tofile="/dev/null" if current is None else f"b/{rel}",
                    )
                )
            )
        return "\n".join(c for c in chunks if c)
