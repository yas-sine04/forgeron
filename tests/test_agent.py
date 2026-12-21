"""Tests de la boucle d'agent avec un faux LLM scripté (aucun modèle réel nécessaire)."""

from __future__ import annotations

import json

from forgeron.agent import Agent
from forgeron.config import Config
from forgeron.llm.base import LLMClient, LLMResponse, Message, ModelInfo, ToolCall, ToolsNotSupported, Usage
from forgeron.tools import build_registry
from forgeron.ui import AgentUI, Approval


class ScriptedLLM(LLMClient):
    provider = "fake"

    def __init__(self, script, supports_tools=True, prompt_tokens=100):
        super().__init__("fake-model")
        self.script = list(script)
        self.calls: list[dict] = []
        self.supports_tools = supports_tools
        self.prompt_tokens = prompt_tokens

    def chat(self, messages, tools=None, on_text=None, on_thinking=None):
        self.calls.append({"messages": [m.to_dict() for m in messages], "tools": tools})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(messages, tools)
        if isinstance(item, str):
            item = Message("assistant", item)
        if on_text and item.content:
            on_text(item.content)
        return LLMResponse(item, Usage(self.prompt_tokens, 10))

    def list_models(self):
        return [ModelInfo("fake-model")]

    def model_info(self, model=None):
        return ModelInfo("fake-model", supports_tools=self.supports_tools)


class RecordingUI(AgentUI):
    def __init__(self, approve=True):
        self.approve = approve
        self.events: list[tuple] = []
        self.text = ""

    def on_text(self, chunk):
        self.text += chunk

    def on_tool_start(self, tool_name, description, args):
        self.events.append(("start", tool_name))

    def on_tool_end(self, tool_name, result):
        self.events.append(("end", tool_name, result.is_error))

    def on_notice(self, text, style="info"):
        self.events.append(("notice", text))

    def ask_approval(self, tool, args, reason, preview):
        self.events.append(("ask", tool.name, reason, preview))
        return Approval(allow=self.approve, feedback="" if self.approve else "Non merci.")


def call(name, **args):
    return Message("assistant", "", tool_calls=[ToolCall(name, args)])


def make_agent(workspace, script, mode="auto-edit", ui=None, **cfg):
    cfg.setdefault("agent", {"profiles": False, "self_check": False})
    config = Config({"approval_mode": mode, "web": {"enabled": False}, **cfg})
    llm = ScriptedLLM(script)
    return Agent(config, llm, build_registry(config), workspace, ui=ui or RecordingUI()), llm


def test_full_loop_read_edit_answer(workspace):
    (workspace / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    agent, llm = make_agent(workspace, [
        call("read_file", path="calc.py"),
        call("edit_file", path="calc.py", old_string="return a - b", new_string="return a + b"),
        "J'ai corrigé l'addition dans calc.py.",
    ])
    answer = agent.run("corrige add")
    assert answer == "J'ai corrigé l'addition dans calc.py."
    assert (workspace / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
    roles = [m.role for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    # le résultat de read_file a bien été transmis au modèle au 2e appel
    second_call_msgs = llm.calls[1]["messages"]
    assert "1\tdef add(a, b):" in second_call_msgs[-1]["content"]
    assert llm.calls[0]["tools"] and any(t["function"]["name"] == "edit_file" for t in llm.calls[0]["tools"])
    # /undo
    agent.checkpoints.undo()
    assert "a - b" in (workspace / "calc.py").read_text()


def test_tool_calls_written_as_text_are_recovered(workspace):
    (workspace / "a.txt").write_text("contenu secret")
    agent, _ = make_agent(workspace, [
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>',
        "Le fichier contient « contenu secret ».",
    ])
    ui = agent.ui
    assert agent.run("lis a.txt") == "Le fichier contient « contenu secret »."
    assert ("end", "read_file", False) in ui.events
    assert "<tool_call>" not in ui.text  # masqué pendant le streaming


def test_fallback_to_text_protocol_when_tools_unsupported(workspace):
    (workspace / "a.txt").write_text("x")
    agent, llm = make_agent(workspace, [
        ToolsNotSupported("does not support tools"),
        '<tool_call>{"name": "list_dir", "arguments": {}}</tool_call>',
        "Il y a a.txt.",
    ])
    assert agent.run("liste") == "Il y a a.txt."
    assert agent.tool_mode == "text"
    assert llm.calls[1]["tools"] is None
    assert "# Tool calling protocol" in llm.calls[1]["messages"][0]["content"]
    # en mode texte, le résultat d'outil est renvoyé comme message utilisateur
    assert llm.calls[2]["messages"][-1]["role"] == "user"
    assert "<tool_result" in llm.calls[2]["messages"][-1]["content"]


def test_text_mode_selected_from_capabilities(workspace):
    config = Config({"web": {"enabled": False}})
    llm = ScriptedLLM(["ok"], supports_tools=False)
    agent = Agent(config, llm, build_registry(config), workspace)
    assert agent.tool_mode == "text"


def test_unknown_tool_and_invalid_args_are_reported_to_model(workspace):
    agent, llm = make_agent(workspace, [
        Message("assistant", "", tool_calls=[ToolCall("teleport", {}), ToolCall("read_file", {})]),
        "Désolé.",
    ])
    agent.run("x")
    tool_msgs = [m for m in agent.messages if m.role == "tool"]
    assert "unknown tool 'teleport'" in tool_msgs[0].content
    assert "argument obligatoire manquant" in tool_msgs[1].content


def test_suggest_mode_denial_feedback(workspace):
    ui = RecordingUI(approve=False)
    agent, _ = make_agent(workspace, [call("write_file", path="x.txt", content="hello"), "Ok, je n'écris rien."], mode="suggest", ui=ui)
    agent.run("crée x.txt")
    assert not (workspace / "x.txt").exists()
    ask = next(e for e in ui.events if e[0] == "ask")
    assert ask[1] == "write_file" and "+hello" in ask[3]
    assert "Non merci." in [m for m in agent.messages if m.role == "tool"][0].content


def test_command_approval_flow(workspace):
    ui = RecordingUI(approve=True)
    agent, _ = make_agent(workspace, [call("run_command", command="python3 -c 'print(\"salut\")'"), "fini"], ui=ui)
    agent.run("lance le script")
    tool_msg = [m for m in agent.messages if m.role == "tool"][0]
    assert any(e[0] == "ask" for e in ui.events)  # commande non « lecture seule » : approbation demandée
    assert "salut" in tool_msg.content


def test_repeated_calls_trigger_warning(workspace):
    (workspace / "a.txt").write_text("x")
    agent, _ = make_agent(workspace, [call("read_file", path="a.txt")] * 3 + ["stop"])
    agent.run("boucle")
    last_tool = [m for m in agent.messages if m.role == "tool"][-1]
    assert "WARNING" in last_tool.content


def test_empty_answer_is_nudged_once(workspace):
    agent, llm = make_agent(workspace, ["", "Voici la réponse."])
    assert agent.run("question") == "Voici la réponse."
    assert "Continue" in llm.calls[1]["messages"][-1]["content"]


def test_max_steps(workspace):
    (workspace / "a.txt").write_text("x")
    agent, _ = make_agent(workspace, [call("list_dir")] * 3)
    assert agent.run("x", max_steps=3) == ""
    assert any("Limite de 3 étapes" in e[1] for e in agent.ui.events if e[0] == "notice")


def test_compaction_when_context_full(workspace):
    (workspace / "big.txt").write_text("x")

    def summarizer(messages, tools):
        assert tools is None and "big.txt" in messages[-1].content
        return Message("assistant", "RÉSUMÉ: l'utilisateur a demandé de lire big.txt.")

    agent, llm = make_agent(
        workspace, [call("read_file", path="big.txt"), "lu", summarizer, "suite"],
        context={"keep_recent_messages": 1},
    )
    agent.run("lis big.txt")
    agent.last_prompt_tokens = 15000  # le serveur a signalé un prompt presque plein (fenêtre de 16384)
    agent.run("et ensuite ?")
    contents = [m.content for m in agent.messages]
    assert any("RÉSUMÉ" in c for c in contents)
    assert agent.messages[0].role == "system"
    assert agent.messages[-1].content == "suite"


def test_interrupt_repairs_history(workspace, monkeypatch):
    (workspace / "a.txt").write_text("x")

    def boom(self, ctx, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr("forgeron.tools.files.ListDir.run", boom)
    agent, _ = make_agent(workspace, [
        Message("assistant", "", tool_calls=[ToolCall("read_file", {"path": "a.txt"}), ToolCall("list_dir", {})]),
    ])
    agent.run("x")
    ids = {tc.id for m in agent.messages if m.role == "assistant" for tc in m.tool_calls}
    answered = {m.tool_call_id for m in agent.messages if m.role == "tool"}
    assert ids == answered
    assert agent.messages[-1].role == "assistant"


def test_session_roundtrip(workspace):
    agent, _ = make_agent(workspace, ["bonjour"])
    agent.run("salut")
    data = json.loads(json.dumps(agent.to_dict()))
    agent2, _ = make_agent(workspace, [])
    agent2.load_dict(data)
    assert [m.content for m in agent2.messages[1:]] == ["salut", "bonjour"]


def test_text_recovered_calls_run_sequentially(workspace):
    (workspace / "calc.py").write_text("x = 1\n")
    content = (
        '{"name": "read_file", "arguments": {"path": "calc.py"}}\n'
        '{"name": "write_file", "arguments": {"path": "calc.py", "content": "inventé"}}\n'
        '{"name": "list_dir", "arguments": {}}'
    )
    agent, _ = make_agent(workspace, [content, "fini"])
    agent.run("corrige")
    assert (workspace / "calc.py").read_text() == "x = 1\n"  # l'écriture inventée n'a pas été exécutée
    tool_msgs = [m for m in agent.messages if m.role == "tool"]
    assert len(tool_msgs) == 1 and "NOT executed" in tool_msgs[0].content
    assistant = agent.messages[2]
    assert [tc.name for tc in assistant.tool_calls] == ["read_file"]


def test_degenerate_output_is_retried(workspace):
    from forgeron.llm.base import DegenerateOutput, LLMError

    agent, llm = make_agent(workspace, [DegenerateOutput("boucle"), LLMError("prediction aborted, token repeat limit reached"), "ok"])
    assert agent.run("x") == "ok"
    assert "degenerated" in llm.calls[2]["messages"][-1]["content"]


def test_switch_model_reevaluates_tool_mode(workspace):
    agent, llm = make_agent(workspace, [])
    assert agent.tool_mode == "native"
    llm.supports_tools = False
    agent.switch_model("autre-modele")
    assert agent.llm.model == "autre-modele" and agent.tool_mode == "text"
    assert "# Tool calling protocol" in agent.messages[0].content


def test_invalid_text_tool_call_triggers_a_retry(workspace):
    broken = '{"name": "write_file", "arguments": {"path": "a.py", "content": "x = 1" ?? }'
    agent, llm = make_agent(workspace, [
        broken,
        '{"name": "write_file", "arguments": {"path": "a.py", "content": "x = 1\\n"}}',
        "Fichier créé.",
    ], mode="full-auto")
    assert agent.run("crée a.py") == "Fichier créé."
    assert (workspace / "a.py").read_text() == "x = 1\n"
    assert "not valid JSON" in llm.calls[1]["messages"][-1]["content"]


def test_invalid_text_tool_call_retries_are_bounded(workspace):
    broken = '{"name": "write_file", "arguments": {"path": "a.py" ?? }'
    agent, llm = make_agent(workspace, [broken, broken, broken], mode="full-auto")
    assert agent.run("crée a.py") == broken
    assert len(llm.calls) == 3


def test_profile_guidance_is_added_to_the_request(workspace):
    agent, llm = make_agent(workspace, ["ok"], agent={"profiles": True, "self_check": False})
    agent.run("Implémente un réseau de neurones pour classifier des articles")
    sent = llm.calls[0]["messages"][-1]["content"]
    assert sent.startswith("Implémente un réseau de neurones")
    assert "exact column names" in sent and "update_plan" in sent


def test_self_check_runs_once_after_file_changes(workspace):
    agent, llm = make_agent(workspace, [
        call("write_file", path="a.py", content="def f():\n    return 1\n"),
        "Fait.",
        call("read_file", path="a.py"),
        "Vérifié : f existe.",
    ], mode="full-auto", agent={"profiles": False, "self_check": True})
    assert agent.run("crée a.py avec une fonction f") == "Vérifié : f existe."
    verify = llm.calls[2]["messages"][-1]["content"]
    assert "self-check" in verify and "crée a.py avec une fonction f" in verify
    assert len(llm.calls) == 4


def test_no_self_check_without_file_changes(workspace):
    agent, llm = make_agent(workspace, ["Bonjour !"], agent={"profiles": False, "self_check": True})
    assert agent.run("salut") == "Bonjour !"
    assert len(llm.calls) == 1


def test_compaction_keeps_current_request_verbatim(workspace):
    (workspace / "big.txt").write_text("x")
    request = "Écris entrainer(chemin_csv) au niveau du module, colonne « texte »."
    agent, llm = None, None

    def summarizer(messages, tools):
        return Message("assistant", "RÉSUMÉ vague.")

    def list_and_fill(messages, tools):
        llm.prompt_tokens = 15000  # le serveur signale un contexte presque plein au milieu de la boucle
        return call("list_dir")

    agent, llm = make_agent(
        workspace,
        [call("read_file", path="big.txt"), list_and_fill, summarizer, "fin"],
        context={"keep_recent_messages": 2},
    )
    agent.run(request)
    note = next(m.content for m in agent.messages if "RÉSUMÉ" in m.content)
    assert request in note
