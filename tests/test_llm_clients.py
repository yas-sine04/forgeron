import json

import httpx
import pytest

from forgeron.llm import pick_model
from forgeron.llm.base import LLMError, Message, ToolCall, ToolsNotSupported
from forgeron.llm.ollama import OllamaClient
from forgeron.llm.openai_compat import OpenAICompatClient


def ndjson(*objs) -> str:
    return "\n".join(json.dumps(o) for o in objs) + "\n"


def test_ollama_streaming_with_tools_and_thinking():
    seen = {}

    def handler(request: httpx.Request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "tools", "thinking"],
                                             "model_info": {"qwen3.context_length": 40960}})
        body = json.loads(request.content)
        seen.update(body)
        return httpx.Response(200, text=ndjson(
            {"message": {"role": "assistant", "content": "", "thinking": "Je dois lire "}},
            {"message": {"role": "assistant", "content": "", "thinking": "le fichier."}},
            {"message": {"role": "assistant", "content": "Lecture.", "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}]}},
            {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
             "prompt_eval_count": 120, "eval_count": 30},
        ))

    client = OllamaClient("qwen3:8b", transport=httpx.MockTransport(handler), num_ctx=8192)
    text, thinking = [], []
    history = [
        Message("system", "s"), Message("user", "u"),
        Message("assistant", "", tool_calls=[ToolCall("grep", {"pattern": "x"}, id="c9")]),
        Message("tool", "res", tool_call_id="c9", name="grep"),
    ]
    resp = client.chat(history, tools=[{"type": "function", "function": {"name": "read_file"}}],
                       on_text=text.append, on_thinking=thinking.append)
    assert resp.message.tool_calls[0].name == "read_file"
    assert resp.message.tool_calls[0].arguments == {"path": "a.py"}
    assert resp.message.thinking == "Je dois lire le fichier." and "".join(text) == "Lecture."
    assert resp.usage.prompt_tokens == 120
    assert seen["think"] is True and seen["options"]["num_ctx"] == 8192
    assert seen["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"pattern": "x"}
    assert seen["messages"][3] == {"role": "tool", "content": "res", "tool_name": "grep"}
    assert client.model_info().context_length == 40960


def test_ollama_tools_not_supported_and_missing_model():
    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        model = json.loads(request.content)["model"]
        if model == "absent":
            return httpx.Response(404, json={"error": "model 'absent' not found"})
        return httpx.Response(400, json={"error": "registry.ollama.ai/library/gemma does not support tools"})

    client = OllamaClient("gemma", transport=httpx.MockTransport(handler))
    with pytest.raises(ToolsNotSupported):
        client.chat([Message("user", "x")], tools=[{"type": "function", "function": {"name": "t"}}])
    client.model = "absent"
    with pytest.raises(LLMError, match="ollama pull absent"):
        client.chat([Message("user", "x")])


def test_ollama_inline_think_tags_are_split():
    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        return httpx.Response(200, text=ndjson(
            {"message": {"content": "<think>hmm"}}, {"message": {"content": "</think>Bonjour"}}, {"done": True, "message": {}},
        ))

    resp = OllamaClient("r1", transport=httpx.MockTransport(handler)).chat([Message("user", "x")])
    assert resp.message.content == "Bonjour" and resp.message.thinking == "hmm"


def test_openai_compat_streaming_tool_call_deltas():
    captured = {}

    def handler(request):
        captured.update(json.loads(request.content))
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "réflexion"}}]},
            {"choices": [{"delta": {"content": "Je lance les tests."}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "run_command", "arguments": ""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"command\": "}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"pytest\"}"}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 9}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = OpenAICompatClient("local", transport=httpx.MockTransport(handler))
    history = [Message("user", "u"), Message("assistant", "", tool_calls=[ToolCall("grep", {"pattern": "x"}, id="c1")]),
               Message("tool", "r", tool_call_id="c1", name="grep")]
    resp = client.chat(history, tools=[{"type": "function", "function": {"name": "run_command"}}])
    call = resp.message.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("call_a", "run_command", {"command": "pytest"})
    assert resp.message.thinking == "réflexion" and resp.finish_reason == "tool_calls"
    assert resp.usage.prompt_tokens == 50
    assert captured["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"pattern": "x"}'
    assert captured["messages"][2] == {"role": "tool", "tool_call_id": "c1", "content": "r"}


def test_pick_model_preferences():
    assert pick_model(["llama3.2:3b", "qwen2.5-coder:7b", "nomic-embed-text"]) == "qwen2.5-coder:7b"
    assert pick_model(["qwen3-coder:30b", "devstral:24b"]) == "qwen3-coder:30b"
    assert pick_model(["nomic-embed-text", "phi4:14b"]) == "phi4:14b"
    assert pick_model([]) is None
