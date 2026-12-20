import pytest

from forgeron.tools.base import ToolError
from forgeron.tools.files import EditFile, compute_edit

SRC = """def f(x):
    if x > 0:
        return x * 2
    return 0


def g():
    return 1
"""


def test_exact_unique():
    new, line, strategy = compute_edit(SRC, "return x * 2", "return x * 3")
    assert "return x * 3" in new and line == 3 and strategy == "exact"


def test_ambiguous_raises_with_lines():
    src = "a = 1\nb = 1\n"
    with pytest.raises(ToolError, match="2 fois"):
        compute_edit(src, "= 1", "= 2")
    new, _, _ = compute_edit(src, "= 1", "= 2", replace_all=True)
    assert new == "a = 2\nb = 2\n"


def test_trailing_whitespace_tolerated():
    src = "x = 1   \ny = 2\n"
    new, _, strategy = compute_edit(src, "x = 1\ny = 2", "x = 10\ny = 20")
    assert new == "x = 10\ny = 20\n" and strategy == "espaces de fin ignorés"


def test_indentation_tolerated_and_reindented():
    old = "if x > 0:\n    return x * 2"  # le modèle a oublié l'indentation de base
    new_text = "if x >= 0:\n    return x * 4"
    new, line, strategy = compute_edit(SRC, old, new_text)
    assert strategy == "indentation ignorée" and line == 2
    assert "    if x >= 0:\n        return x * 4\n" in new


def test_not_found_suggests_closest():
    with pytest.raises(ToolError) as exc:
        compute_edit(SRC, "if x > 1:\n    return x * 2", "nope")
    msg = str(exc.value)
    assert "introuvable" in msg and "Passage le plus proche" in msg and "lignes 2-3" in msg


def test_identical_strings_rejected():
    with pytest.raises(ToolError):
        compute_edit(SRC, "def g", "def g")


def test_edit_tool_strips_line_numbers_and_records_checkpoint(ctx, workspace):
    p = workspace / "m.py"
    p.write_text(SRC)
    tool = EditFile()
    res = tool.run(ctx, path="m.py", old_string="3\t        return x * 2", new_string="3\t        return x + 2")
    assert "return x + 2" in p.read_text() and not res.is_error
    assert ctx.checkpoints.undo() and p.read_text() == SRC


def test_edit_tool_preserves_crlf(ctx, workspace):
    p = workspace / "w.txt"
    p.write_bytes(b"un\r\ndeux\r\ntrois\r\n")
    EditFile().run(ctx, path="w.txt", old_string="deux", new_string="DEUX")
    assert p.read_bytes() == b"un\r\nDEUX\r\ntrois\r\n"


def test_edit_tool_reports_syntax_error(ctx, workspace):
    p = workspace / "s.py"
    p.write_text("x = 1\n")
    res = EditFile().run(ctx, path="s.py", old_string="x = 1", new_string="x = (1")
    assert "Vérification syntaxique" in res.content


def test_edit_creates_missing_file_with_empty_old(ctx, workspace):
    EditFile().run(ctx, path="new/file.txt", old_string="", new_string="bonjour\n")
    assert (workspace / "new/file.txt").read_text() == "bonjour\n"


def test_preview_is_unified_diff(ctx, workspace):
    (workspace / "a.py").write_text(SRC)
    diff = EditFile().preview(ctx, {"path": "a.py", "old_string": "return 1", "new_string": "return 2"})
    assert diff.startswith("--- a/a.py") and "-    return 1" in diff and "+    return 2" in diff


def test_reindent_per_line_when_model_drops_all_indentation():
    # Cas réel observé avec qwen3:4b : lignes de niveaux différents écrites sans indentation.
    src = (
        "def moyenne(valeurs):\n"
        "    total = 0\n"
        "    for v in valeurs:\n"
        "        total += v\n"
        "    return total / len(valeurs) + 1\n"
    )
    new, _, strategy = compute_edit(
        src, "total += v\nreturn total / len(valeurs) + 1", "total += v\nreturn total / len(valeurs)"
    )
    assert strategy == "indentation ignorée"
    assert new.endswith("        total += v\n    return total / len(valeurs)\n")


def test_reindent_with_inserted_lines_keeps_relative_indent():
    src = "class A:\n    def f(self):\n        return 1\n"
    new, _, _ = compute_edit(
        src,
        "def f(self):\n    return 1",
        "def f(self):\n    x = 2\n    return x",
    )
    assert new == "class A:\n    def f(self):\n        x = 2\n        return x\n"


def test_reindent_tabs():
    src = "func main() {\n\tif ok {\n\t\trun()\n\t}\n}\n"
    new, _, _ = compute_edit(src, "if ok {\n\trun()\n}", "if ok {\n\trun()\n\tstop()\n}")
    assert new == "func main() {\n\tif ok {\n\t\trun()\n\t\tstop()\n\t}\n}\n"
