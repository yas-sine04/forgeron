"""Vérification syntaxique rapide après écriture : un retour immédiat très utile aux modèles locaux."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def _run(cmd: list[str], timeout: int = 15) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip()[:1500] or "erreur de syntaxe"
    return None


def check_syntax(path: Path) -> str | None:
    """Renvoie un message d'erreur, ou None si le fichier semble valide (ou non vérifiable)."""
    ext = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if ext in (".py", ".pyw"):
        try:
            compile(text, str(path), "exec", dont_inherit=True)
        except SyntaxError as exc:
            line = (exc.text or "").rstrip()
            return f"SyntaxError ligne {exc.lineno} : {exc.msg}" + (f"\n    {line}" if line else "")
        return None
    if ext == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"JSON invalide ligne {exc.lineno}, colonne {exc.colno} : {exc.msg}"
        return None
    if ext == ".toml":
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            return f"TOML invalide : {exc}"
        return None
    if ext in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError:
            return None
        try:
            list(yaml.safe_load_all(text))
        except yaml.YAMLError as exc:
            return f"YAML invalide : {exc}"
        return None
    if ext in (".js", ".mjs", ".cjs") and shutil.which("node"):
        return _run(["node", "--check", str(path)])
    if ext in (".sh", ".bash") and shutil.which("bash"):
        return _run(["bash", "-n", str(path)])
    if ext == ".php" and shutil.which("php"):
        return _run(["php", "-l", str(path)])
    if ext == ".rb" and shutil.which("ruby"):
        return _run(["ruby", "-c", str(path)])
    return None
