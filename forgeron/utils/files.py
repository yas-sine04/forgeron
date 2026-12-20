"""Parcours des fichiers d'un projet (respecte .gitignore quand le projet est un dépôt git)."""

from __future__ import annotations

import fnmatch
import os
import subprocess
from pathlib import Path

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".env", "env",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "target",
    ".next", ".nuxt", ".svelte-kit", ".idea", ".vscode", ".gradle", "coverage", ".cache",
    ".forgeron", ".eggs", ".terraform", ".dart_tool", "Pods", "bower_components",
}
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".psd", ".pdf",
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".jar", ".war", ".class",
    ".so", ".dll", ".dylib", ".exe", ".bin", ".o", ".a", ".lib", ".obj", ".pyc", ".pyo",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".wav", ".ogg", ".flac",
    ".avi", ".mov", ".mkv", ".webm", ".sqlite", ".db", ".sqlite3", ".pkl", ".npy", ".npz",
    ".h5", ".onnx", ".pt", ".pth", ".safetensors", ".gguf", ".parquet", ".wasm",
}


def is_git_repo(root: Path) -> bool:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=root, capture_output=True, text=True, timeout=5,
        )
        return r.returncode == 0 and r.stdout.strip() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _git_files(root: Path) -> list[str] | None:
    try:
        r = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root, capture_output=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    files = [f for f in r.stdout.decode("utf-8", "replace").split("\0") if f]
    return [f for f in files if (root / f).is_file()]


def _walk_files(root: Path, limit: int) -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.endswith(".egg-info") and not (d.startswith(".") and d not in {".github", ".gitlab"})
        )
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), root)
            out.append(rel.replace(os.sep, "/"))
            if len(out) >= limit:
                return out
    return out


def list_project_files(root: Path, limit: int = 20000) -> list[str]:
    """Chemins relatifs (séparateur « / ») des fichiers du projet."""
    files = _git_files(root) if (root / ".git").exists() or is_git_repo(root) else None
    if files is None:
        files = _walk_files(root, limit)
    files = [f for f in files if not any(part in IGNORED_DIRS for part in f.split("/")[:-1])]
    return files[:limit]


def is_binary_path(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(8000)
    except OSError:
        return True
    return b"\x00" in chunk


def read_text(path: Path, max_bytes: int | None = None) -> str:
    with open(path, "rb") as fh:
        data = fh.read() if max_bytes is None else fh.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def match_glob(path: str, pattern: str) -> bool:
    """fnmatch avec gestion de ** et des motifs sans répertoire (ex. « *.py »)."""
    pattern = pattern.strip()
    if pattern.startswith("./"):
        pattern = pattern[2:]
    if "/" not in pattern:
        return fnmatch.fnmatch(path.rsplit("/", 1)[-1], pattern)
    if fnmatch.fnmatch(path, pattern):
        return True
    # "src/**/*.py" doit aussi matcher "src/a.py"
    if "**/" in pattern and fnmatch.fnmatch(path, pattern.replace("**/", "")):
        return True
    return False


def tree(root: Path, max_depth: int = 2, max_entries: int = 120, files: list[str] | None = None) -> str:
    """Arborescence compacte du projet, pour donner du contexte au modèle."""
    files = files if files is not None else list_project_files(root, limit=5000)
    nodes: dict[str, set[str]] = {"": set()}
    for f in files:
        parts = f.split("/")
        for depth in range(min(len(parts), max_depth + 1)):
            parent = "/".join(parts[:depth])
            is_dir = depth < len(parts) - 1
            name = parts[depth] + ("/" if is_dir else "")
            nodes.setdefault(parent, set()).add(name)
    lines: list[str] = []
    count = 0

    def render(prefix: str, rel: str, depth: int) -> None:
        nonlocal count
        entries = sorted(nodes.get(rel, set()), key=lambda n: (not n.endswith("/"), n.lower()))
        for name in entries:
            if count >= max_entries:
                return
            lines.append(f"{prefix}{name}")
            count += 1
            if name.endswith("/") and depth < max_depth:
                child = (rel + "/" if rel else "") + name[:-1]
                render(prefix + "  ", child, depth + 1)

    render("", "", 0)
    if count >= max_entries:
        lines.append(f"… ({len(files)} fichiers au total)")
    return "\n".join(lines)
