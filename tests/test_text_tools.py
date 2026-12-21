from forgeron.llm.base import Message, ThinkTagFilter, ToolCall
from forgeron.llm.text_tools import (
    ToolCallStreamFilter,
    parse_tool_calls,
    render_tools_prompt,
    to_text_protocol,
)

KNOWN = ["read_file", "run_command", "edit_file"]


def test_parse_tagged_call():
    text = 'Je lis le fichier.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
    clean, calls = parse_tool_calls(text, KNOWN)
    assert clean == "Je lis le fichier."
    assert len(calls) == 1 and calls[0].name == "read_file" and calls[0].arguments == {"path": "a.py"}


def test_parse_multiple_and_unclosed_tag():
    text = (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n'
        '<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}'
    )
    _, calls = parse_tool_calls(text, KNOWN)
    assert [c.name for c in calls] == ["read_file", "run_command"]


def test_parse_lenient_variants():
    # guillemets simples / True Python, clé "parameters", virgule finale
    text = "<tool_call>{'name': 'edit_file', 'parameters': {'path': 'x', 'replace_all': True}}</tool_call>"
    _, calls = parse_tool_calls(text, KNOWN)
    assert calls[0].arguments == {"path": "x", "replace_all": True}
    text = '<tool_call>{"name": "read_file", "arguments": {"path": "x",},}</tool_call>'
    _, calls = parse_tool_calls(text, KNOWN)
    assert calls[0].arguments == {"path": "x"}


def test_parse_arguments_as_json_string():
    text = '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"b.py\\"}"}</tool_call>'
    _, calls = parse_tool_calls(text, KNOWN)
    assert calls[0].arguments == {"path": "b.py"}


def test_parse_fenced_and_bare_json():
    fenced = 'Voici :\n```json\n{"name": "run_command", "arguments": {"command": "pytest"}}\n```'
    clean, calls = parse_tool_calls(fenced, KNOWN)
    assert calls[0].arguments == {"command": "pytest"} and clean == "Voici :"
    bare = '{"name": "read_file", "arguments": {"path": "c.py"}}'
    clean, calls = parse_tool_calls(bare, KNOWN)
    assert clean == "" and calls[0].name == "read_file"


def test_unknown_tool_and_plain_json_are_ignored():
    _, calls = parse_tool_calls('{"name": "hack", "arguments": {}}', KNOWN)
    assert calls == []
    text = 'Exemple de config :\n```json\n{"name": "mon-projet", "version": "1.0"}\n```'
    clean, calls = parse_tool_calls(text, KNOWN)
    assert calls == [] and clean == text


def test_openai_style_function_object():
    _, calls = parse_tool_calls('<tool_call>{"function": {"name": "read_file", "arguments": {"path": "z"}}}</tool_call>', KNOWN)
    assert calls[0].arguments == {"path": "z"}


def test_to_text_protocol_groups_results():
    call = ToolCall(name="read_file", arguments={"path": "a"}, id="c1")
    msgs = [
        Message("system", "sys"),
        Message("user", "lis a"),
        Message("assistant", "ok", tool_calls=[call, ToolCall("read_file", {"path": "b"}, id="c2")]),
        Message("tool", "contenu a", tool_call_id="c1", name="read_file"),
        Message("tool", "contenu b", tool_call_id="c2", name="read_file"),
    ]
    out = to_text_protocol(msgs)
    assert [m.role for m in out] == ["system", "user", "assistant", "user"]
    assert out[2].content.count("<tool_call>") == 2
    assert "contenu a" in out[3].content and "contenu b" in out[3].content


def test_render_tools_prompt_lists_parameters():
    schema = [{"type": "function", "function": {"name": "read_file", "description": "Read.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string", "description": "p"}}, "required": ["path"]}}}]
    text = render_tools_prompt(schema)
    assert "## read_file" in text and "path (string, required)" in text and "<tool_call>" in text


def test_stream_filter_hides_tool_calls_split_across_chunks():
    out = []
    f = ToolCallStreamFilter(out.append)
    for chunk in ["Bonjour <to", "ol_call>{\"name\": ", "\"x\"}</tool", "_call> fin"]:
        f.feed(chunk)
    f.flush()
    assert "".join(out) == "Bonjour  fin"


def test_think_tag_filter():
    text, think = [], []
    f = ThinkTagFilter(text.append, think.append)
    for chunk in ["<thi", "nk>je réfléchis</th", "ink>Réponse"]:
        f.feed(chunk)
    f.flush()
    assert f.thinking == "je réfléchis" and f.text == "Réponse"
    assert "".join(text) == "Réponse"


def test_parse_several_bare_json_objects_on_lines():
    text = (
        'Je vais lire puis corriger.\n'
        '{"name": "read_file", "arguments": {"path": "calc.py"}}\n'
        '{"name": "edit_file", "arguments": {"path": "calc.py", "old_string": "a {b}", "new_string": "c"}}'
    )
    clean, calls = parse_tool_calls(text, KNOWN)
    assert [c.name for c in calls] == ["read_file", "edit_file"]
    assert calls[1].arguments["old_string"] == "a {b}"
    assert clean == "Je vais lire puis corriger."


def test_repetition_guard():
    import pytest

    from forgeron.llm.base import DegenerateOutput, RepetitionGuard

    out = []
    guard = RepetitionGuard(out.append)
    for i in range(50):  # texte normal varié
        guard(f"ligne {i} : du contenu différent à chaque fois, valeur={i * 7}\n")
    assert len(out) == 50
    with pytest.raises(DegenerateOutput):
        for _ in range(1000):
            guard("\n")
    guard2 = RepetitionGuard(None)
    with pytest.raises(DegenerateOutput):
        for _ in range(100):
            guard2("return total / len(valeurs)\n")


def test_stream_filter_holds_bare_json_tool_calls():
    out = []
    f = ToolCallStreamFilter(out.append)
    for chunk in ["``", "`json\n{\"name\": \"read_file\", ", "\"arguments\": {\"path\": \"a\"}}\n```"]:
        f.feed(chunk)
    f.flush()
    assert out == [] or "".join(out).strip() == ""
    out2 = []
    f2 = ToolCallStreamFilter(out2.append)
    for chunk in ["{\"version\": ", "\"1.0\"}"]:
        f2.feed(chunk)
    f2.flush()
    assert "".join(out2) == '{"version": "1.0"}'  # JSON ordinaire : affiché à la fin
    out3 = []
    f3 = ToolCallStreamFilter(out3.append)
    f3.feed("```python\nprint(1)\n```")
    f3.flush()
    assert "".join(out3) == "```python\nprint(1)\n```"


def test_repairs_missing_braces_and_paren():
    text = '```json\n{"name": "write_file", "arguments": {"path": "v.py", "content": "A = {\\n}")\n```'
    clean, calls = parse_tool_calls(text, ["write_file"])
    assert calls[0].arguments == {"path": "v.py", "content": "A = {\n}"}
    assert clean == ""


def test_repairs_unescaped_python_docstring_quotes():
    text = '{"name": "edit_file", "arguments": {"path": "s.py", "old_string": "def f():\\n    """Doc."""\\n", "new_string": "y"}}'
    _, calls = parse_tool_calls(text, ["edit_file"])
    assert calls[0].arguments["old_string"] == 'def f():\n    """Doc."""\n'


def test_unrepairable_call_is_left_as_text():
    text = '{"name": "write_file", "arguments": {"path": "a.py" ?? }'
    assert parse_tool_calls(text, ["write_file"]) == (text, [])
