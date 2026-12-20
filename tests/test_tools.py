import shutil
import subprocess

import pytest

from forgeron.config import Config
from forgeron.tools import build_registry
from forgeron.tools.base import ToolError, ToolRegistry
from forgeron.tools.codebase import Outline, SearchCodebase
from forgeron.tools.files import DeleteFile, ListDir, ReadFile, WriteFile
from forgeron.tools.git import Git
from forgeron.tools.plan import UpdatePlan
from forgeron.tools.search import GlobFiles, Grep
from forgeron.tools.shell import RunCommand


def test_read_file_pagination(ctx, workspace):
    (workspace / "big.txt").write_text("\n".join(f"ligne {i}" for i in range(1, 101)))
    res = ReadFile().run(ctx, path="big.txt", offset=10, limit=5)
    assert res.content.splitlines()[0] == "10\tligne 10"
    assert "offset=15" in res.content


def test_read_file_missing_suggests_similar(ctx, workspace):
    (workspace / "src").mkdir()
    (workspace / "src" / "app.py").write_text("x")
    with pytest.raises(ToolError, match="src/app.py"):
        ReadFile().run(ctx, path="app.py")


def test_read_binary_rejected(ctx, workspace):
    (workspace / "img.png").write_bytes(b"\x89PNG\x00\x00")
    with pytest.raises(ToolError, match="binaire"):
        ReadFile().run(ctx, path="img.png")


def test_write_file_creates_dirs_and_checks_syntax(ctx, workspace):
    res = WriteFile().run(ctx, path="pkg/data.json", content='{"a": 1,}')
    assert (workspace / "pkg/data.json").exists()
    assert "JSON invalide" in res.content
    res = WriteFile().run(ctx, path="pkg/ok.py", content="print('ok')")
    assert "Vérification" not in res.content and "créé" in res.content


def test_delete_and_undo(ctx, workspace):
    (workspace / "f.txt").write_text("garde-moi")
    DeleteFile().run(ctx, path="f.txt")
    assert not (workspace / "f.txt").exists()
    ctx.checkpoints.undo()
    assert (workspace / "f.txt").read_text() == "garde-moi"


def _populate(workspace):
    (workspace / "src").mkdir()
    (workspace / "src" / "auth.py").write_text(
        "import hashlib\n\n\ndef hash_password(password: str) -> str:\n    return hashlib.sha256(password.encode()).hexdigest()\n\n\n"
        "class UserLogin:\n    def check(self, user, password):\n        return hash_password(password) == user.hash\n"
    )
    (workspace / "src" / "util.js").write_text("export function formatDate(d) {\n  return d.toISOString();\n}\nconst add = (a, b) => a + b;\n")
    (workspace / "README.md").write_text("# Projet\n\nUn projet de test.\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "junk.js").write_text("hash_password")


def test_list_dir_and_glob_skip_ignored(ctx, workspace):
    _populate(workspace)
    out = ListDir().run(ctx).content
    assert "src/" in out and "auth.py" in out and "node_modules" not in out
    res = GlobFiles().run(ctx, pattern="*.py")
    assert res.content.strip() == "src/auth.py"
    res = GlobFiles().run(ctx, pattern="src/**/*.js")
    assert "src/util.js" in res.content


@pytest.mark.parametrize("use_rg", [True, False])
def test_grep(ctx, workspace, monkeypatch, use_rg):
    if use_rg and not shutil.which("rg"):
        pytest.skip("ripgrep absent")
    if not use_rg:
        monkeypatch.setattr("forgeron.tools.search.shutil.which", lambda name: None)
    _populate(workspace)
    res = Grep().run(ctx, pattern=r"def \w+_password", glob="*.py")
    assert "src/auth.py:4:" in res.content
    assert "node_modules" not in res.content
    res = Grep().run(ctx, pattern="HASHLIB", ignore_case=True)
    assert "src/auth.py:1:" in res.content


def test_grep_invalid_regex_python(ctx, workspace, monkeypatch):
    monkeypatch.setattr("forgeron.tools.search.shutil.which", lambda name: None)
    (workspace / "a.txt").write_text("x")
    with pytest.raises(ToolError, match="invalide"):
        Grep().run(ctx, pattern="(")


def test_outline_python_and_js(ctx, workspace):
    _populate(workspace)
    out = Outline().run(ctx, path="src/auth.py").content
    assert "L4: def hash_password(password: str) -> str" in out
    assert "class UserLogin" in out and "def check(self, user, password)" in out
    out = Outline().run(ctx, path="src/util.js").content
    assert "formatDate" in out and "const add" in out


def test_search_codebase_finds_concept(ctx, workspace):
    _populate(workspace)
    res = SearchCodebase().run(ctx, query="password hashing login")
    assert res.content.splitlines()[0].startswith("## src/auth.py")


def test_run_command_exit_code_and_output(ctx):
    res = RunCommand().run(ctx, command="echo bonjour && exit 3")
    assert "bonjour" in res.content and "code de sortie : 3" in res.content and res.is_error


def test_run_command_timeout(ctx):
    res = RunCommand().run(ctx, command="sleep 5", timeout=1)
    assert "délai" in res.content and res.is_error


def test_run_command_streams_output(ctx):
    lines = []
    ctx.state["command_output_sink"] = lines.append
    RunCommand().run(ctx, command="printf 'a\\nb\\n'")
    assert lines == ["a\n", "b\n"]


def test_git_tool(ctx, workspace):
    if not shutil.which("git"):
        pytest.skip("git absent")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / "a.txt").write_text("x")
    res = Git().run(ctx, action="status")
    assert "a.txt" in res.content


def test_plan_normalizes_statuses(ctx):
    res = UpdatePlan().run(ctx, steps=[{"step": "lire", "status": "done"}, {"step": "corriger", "status": "doing"}, "tester"])
    assert [s["status"] for s in ctx.plan] == ["completed", "in_progress", "pending"]
    assert "☑ lire" in res.content


def test_registry_validation_aliases_and_coercion():
    reg = build_registry(Config())
    tool = reg.get("read_file")
    args, errors = ToolRegistry.validate(tool, {"file_path": "a.py", "offset": "10", "junk": 1})
    assert errors == [] and args == {"path": "a.py", "offset": 10}
    args, errors = ToolRegistry.validate(reg.get("edit_file"), {"path": "a", "old_string": "x", "new_string": "y", "replace_all": "true"})
    assert args["replace_all"] is True
    _, errors = ToolRegistry.validate(tool, {})
    assert "obligatoire" in errors[0]
    args, errors = ToolRegistry.validate(reg.get("git"), {"action": "STATUS"})
    assert args["action"] == "status" and not errors
    _, errors = ToolRegistry.validate(reg.get("git"), {"action": "push"})
    assert errors
    _, errors = ToolRegistry.validate(tool, {"__raw__": "{bad"})
    assert "JSON invalides" in errors[0]


def test_registry_without_web():
    reg = build_registry(Config({"web": {"enabled": False}}))
    assert "web_search" not in reg.names() and "read_file" in reg.names()
    assert len(build_registry(Config()).names()) == 18
