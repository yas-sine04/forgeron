"""Boucle de l'agent : LLM -> appels d'outils -> résultats -> LLM… jusqu'à la réponse finale."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Callable

from .checkpoints import CheckpointManager
from .config import Config, cache_dir
from .context import build_system_prompt, compact_messages, conversation_tokens
from .llm.base import (
    DegenerateOutput,
    LLMClient,
    LLMError,
    LLMResponse,
    Message,
    RepetitionGuard,
    ThinkingNotSupported,
    ToolCall,
    ToolsNotSupported,
)
from .llm.ollama import OllamaClient
from .llm.text_tools import (
    ToolCallStreamFilter,
    INVALID_CALL_NUDGE,
    looks_like_tool_call,
    parse_tool_calls,
    render_tools_prompt,
    to_text_protocol,
)
from .profiles import VERIFY_PROMPT, guidance_for
from .permissions import Decision, PermissionPolicy
from .tools.base import ToolContext, ToolError, ToolRegistry, ToolResult
from .ui import AgentUI
from .utils.text import truncate_middle
from .web.http import WebClient

NUDGE = "Continue: either call a tool to make progress, or give your final answer to the user."
REPEAT_NUDGE = (
    "Your previous reply degenerated into endlessly repeated text and was discarded. Reply again, "
    "concisely: call exactly ONE tool, or give your final answer."
)


def _is_degenerate(exc: LLMError) -> bool:
    return isinstance(exc, DegenerateOutput) or "repeat limit" in str(exc).lower()


def make_web_factory(config: Config) -> Callable[[], WebClient]:
    def factory() -> WebClient:
        return WebClient(
            user_agent=config.get("web.user_agent"),
            timeout=float(config.get("web.timeout", 20)),
            cache_path=cache_dir() / "web.sqlite",
            default_ttl=float(config.get("web.cache_ttl_hours", 24)) * 3600,
        )

    return factory


class Agent:
    def __init__(
        self,
        config: Config,
        llm: LLMClient,
        registry: ToolRegistry,
        workspace: Path,
        ui: AgentUI | None = None,
        policy: PermissionPolicy | None = None,
        web_factory: Callable[[], WebClient] | None = None,
    ):
        self.config = config
        self.llm = llm
        self.registry = registry
        self.workspace = workspace.resolve()
        self.ui = ui or AgentUI()
        self.policy = policy or PermissionPolicy(
            mode=config.get("approval_mode"), web_enabled=bool(config.get("web.enabled", True))
        )
        self.checkpoints = CheckpointManager()
        self.ctx = ToolContext(
            workspace=self.workspace,
            config=config,
            checkpoints=self.checkpoints,
            web_factory=web_factory or make_web_factory(config),
        )
        self.ctx.state["command_output_sink"] = self.ui.on_tool_output
        self._requested_ctx = getattr(llm, "num_ctx", None)
        self._clamp_context_window()
        self.tool_mode = self._initial_tool_mode()
        self.messages: list[Message] = [Message(role="system", content=self._system_prompt())]
        self.last_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._recent_calls: deque[str] = deque(maxlen=10)
        self._dropped_calls = 0
        self._invalid_call = False
        self.turn_request = ""

    # ------------------------------------------------------------------ configuration
    def _initial_tool_mode(self) -> str:
        mode = self.config.get("tool_mode", "auto")
        if mode in ("native", "text"):
            return mode
        try:
            info = self.llm.model_info()
            if info.supports_tools is False:
                return "text"
        except Exception:  # noqa: BLE001 - une info indisponible ne doit pas bloquer
            pass
        return "native"

    def _clamp_context_window(self) -> None:
        """Ne demande jamais plus de contexte que ce que le modèle sait gérer."""
        if not isinstance(self.llm, OllamaClient):
            return
        try:
            max_ctx = self.llm.model_info().context_length
        except Exception:  # noqa: BLE001
            return
        if max_ctx and max_ctx < self.llm.num_ctx:
            self.llm.num_ctx = max_ctx
            self.config.set("ollama.num_ctx", max_ctx)

    def switch_model(self, name: str) -> None:
        """Change de modèle à chaud (capacités, fenêtre de contexte et prompt réévalués)."""
        self.llm.model = name
        self.config.set("model", name)
        if isinstance(self.llm, OllamaClient) and self._requested_ctx:
            self.llm.num_ctx = self._requested_ctx
            self.config.set("ollama.num_ctx", self._requested_ctx)
        self._clamp_context_window()
        configured = self.config.get("tool_mode", "auto")
        self.tool_mode = configured if configured in ("native", "text") else self._initial_tool_mode()
        self.refresh_system_prompt()

    @property
    def context_window(self) -> int:
        return self.config.context_window

    def _system_prompt(self) -> str:
        extra = render_tools_prompt(self.registry.schemas()) if self.tool_mode == "text" else ""
        return build_system_prompt(self.workspace, extra, self.context_window)

    def refresh_system_prompt(self) -> None:
        self.messages[0] = Message(role="system", content=self._system_prompt())

    def set_tool_mode(self, mode: str) -> None:
        self.tool_mode = mode
        self.refresh_system_prompt()

    def set_registry(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self.refresh_system_prompt()

    def reset(self) -> None:
        self.messages = [Message(role="system", content=self._system_prompt())]
        self.ctx.plan.clear()
        self._recent_calls.clear()
        self.last_prompt_tokens = 0

    def max_tool_chars(self) -> int:
        configured = int(self.config.get("context.max_tool_output_chars", 12000))
        by_window = int(self.context_window * 3.5 * 0.3)
        return max(2000, min(configured, by_window))

    # ------------------------------------------------------------------ contexte
    def estimated_tokens(self) -> int:
        schema_chars = len(json.dumps(self.registry.schemas())) if self.tool_mode == "native" else 0
        return conversation_tokens(self.messages, schema_chars)

    def _shrink_old_tool_results(self, keep_last: int = 6, max_chars: int = 1200) -> bool:
        """Raccourcit les vieux résultats d'outils et les longs raisonnements écrits en texte par le modèle
        (les petits modèles « pensent à voix haute » dans leurs réponses, ce qui remplit vite le contexte)."""
        changed = False
        marker = "\n[… {n} caractères retirés pour économiser le contexte …]\n"
        for role, keep, limit in (("tool", keep_last, max_chars), ("assistant", 2, max_chars * 2)):
            idx = [i for i, m in enumerate(self.messages) if m.role == role]
            for i in idx[:-keep] if len(idx) > keep else []:
                m = self.messages[i]
                if len(m.content) > limit:
                    m.content = truncate_middle(m.content, limit, marker)
                    changed = True
        return changed

    def maybe_compact(self, force: bool = False) -> bool:
        threshold = float(self.config.get("context.compact_threshold", 0.75)) * self.context_window
        used = max(self.estimated_tokens(), self.last_prompt_tokens)
        if not force and used < threshold:
            return False
        if not force and self._shrink_old_tool_results() and self.estimated_tokens() < threshold:
            self.last_prompt_tokens = 0
            return True
        self.ui.on_notice("🗜  Contexte presque plein : compaction de la conversation…", "dim")
        try:
            new_messages, summary = compact_messages(
                self.messages, self.llm, keep_recent=int(self.config.get("context.keep_recent_messages", 8)),
                pinned_request=self.turn_request,
            )
        except LLMError as exc:
            self.ui.on_notice(f"Compaction impossible : {exc}", "warning")
            return False
        if summary:
            self.messages = new_messages
            self.last_prompt_tokens = 0
            if self.estimated_tokens() >= threshold:  # les messages récents sont eux-mêmes trop gros
                self._shrink_old_tool_results(keep_last=1, max_chars=800)
            self.ui.on_notice(f"✓ Conversation compactée (~{self.estimated_tokens()} tokens).", "dim")
            return True
        return False

    # ------------------------------------------------------------------ LLM
    def _call_llm(self) -> LLMResponse:
        known = self.registry.names()
        self._dropped_calls = 0
        # Affichage en streaming : on masque les blocs <tool_call> et on coupe les boucles de répétition.
        text_filter = ToolCallStreamFilter(self.ui.on_text)
        on_text = RepetitionGuard(text_filter.feed)
        on_thinking = RepetitionGuard(self.ui.on_thinking)
        self.ui.on_llm_start()
        try:
            while True:
                try:
                    if self.tool_mode == "native":
                        resp = self.llm.chat(
                            self.messages, tools=self.registry.schemas(),
                            on_text=on_text, on_thinking=on_thinking,
                        )
                    else:
                        resp = self.llm.chat(
                            to_text_protocol(self.messages), tools=None,
                            on_text=on_text, on_thinking=on_thinking,
                        )
                    break
                except ToolsNotSupported:
                    if self.tool_mode == "text":
                        raise
                    self.ui.on_notice("ℹ  Ce modèle ne gère pas les outils natifs : passage au protocole texte.", "dim")
                    self.set_tool_mode("text")
                except ThinkingNotSupported:
                    if isinstance(self.llm, OllamaClient) and self.llm.think != "off":
                        self.llm.think = "off"
                        continue
                    raise
            text_filter.flush()
        finally:
            self.ui.on_llm_end()

        msg = resp.message
        # Certains modèles écrivent leurs appels d'outils dans le texte au lieu d'utiliser l'API native.
        if not msg.tool_calls and msg.content and looks_like_tool_call(msg.content):
            clean, calls = parse_tool_calls(msg.content, known)
            if calls:
                msg.content, msg.tool_calls = clean, self._sequential_calls(calls)
            else:
                self._invalid_call = True
        self.last_prompt_tokens = resp.usage.prompt_tokens or self.last_prompt_tokens
        self.total_completion_tokens += resp.usage.completion_tokens
        return resp

    def _sequential_calls(self, calls: list[ToolCall]) -> list[ToolCall]:
        """Appels écrits en texte : le modèle enchaîne souvent « lire puis modifier » sans attendre les
        résultats (et invente donc le contenu). On n'exécute que les lectures de tête, ou une seule
        action si elle vient en premier ; les suivantes sont ignorées et le modèle en est averti."""
        kept: list[ToolCall] = []
        for call in calls:
            tool = self.registry.get(call.name)
            if tool is None or tool.kind in ("read", "web", "meta"):
                kept.append(call)
                continue
            if not kept:
                kept.append(call)
            break
        self._dropped_calls = len(calls) - len(kept)
        return kept

    # ------------------------------------------------------------------ outils
    def _execute(self, call: ToolCall) -> ToolResult:
        tool = self.registry.get(call.name)
        if tool is None:
            return ToolResult(
                f"Error: unknown tool '{call.name}'. Available tools: {', '.join(self.registry.names())}",
                is_error=True, summary=f"outil inconnu : {call.name}",
            )
        args, errors = self.registry.validate(tool, call.arguments)
        description = tool.describe_call(args or call.arguments)
        self.ui.on_tool_start(tool.name, description, args)
        if errors:
            result = ToolResult(
                "Error: invalid arguments — " + "; ".join(errors)
                + f"\nExpected parameters: {json.dumps(tool.parameters.get('properties', {}), ensure_ascii=False)[:1500]}",
                is_error=True, summary="; ".join(errors),
            )
            self.ui.on_tool_end(tool.name, result)
            return result

        decision, reason = self.policy.check(tool, args, self.ctx)
        if decision is Decision.DENY:
            result = ToolResult(f"Error: action not allowed ({reason}).", is_error=True, summary=reason)
            self.ui.on_tool_end(tool.name, result)
            return result
        if decision is Decision.ASK:
            try:
                preview = tool.preview(self.ctx, args)
            except Exception as exc:  # noqa: BLE001
                preview = f"(aperçu indisponible : {exc})"
            approval = self.ui.ask_approval(tool, args, reason, preview)
            if not approval.allow:
                result = ToolResult(approval.feedback or "The user denied this action.", is_error=True, summary="refusé")
                self.ui.on_tool_end(tool.name, result)
                return result
            if approval.always:
                rule = self.policy.remember(tool, args)
                self.ui.on_notice(f"  (toujours autorisé pour cette session : {rule})", "dim")

        try:
            result = tool.run(self.ctx, **args)
        except ToolError as exc:
            result = ToolResult(f"Error: {exc}", is_error=True, summary=str(exc).splitlines()[0][:200])
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - un outil ne doit jamais faire planter l'agent
            result = ToolResult(f"Error: {type(exc).__name__}: {exc}", is_error=True, summary=f"{type(exc).__name__}: {exc}"[:200])

        result.content = truncate_middle(result.content, self.max_tool_chars())
        signature = call.name + json.dumps(args, sort_keys=True, ensure_ascii=False)
        repeats = sum(1 for s in self._recent_calls if s == signature)
        self._recent_calls.append(signature)
        if repeats >= 2:
            result.content += (
                f"\n\nWARNING: you already made this exact call {repeats} times. Do not repeat it: "
                "change your approach, or give your final answer."
            )
        self.ui.on_tool_end(tool.name, result)
        if tool.name == "update_plan" and not result.is_error:
            self.ui.on_plan(self.ctx.plan)
        return result

    def _repair_history(self) -> None:
        """Garantit que chaque appel d'outil a un résultat (après une interruption)."""
        answered = {m.tool_call_id for m in self.messages if m.role == "tool"}
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m.role == "assistant" and m.tool_calls:
                missing = [tc for tc in m.tool_calls if tc.id not in answered]
                for tc in missing:
                    self.messages.append(
                        Message(role="tool", content="Interrupted by the user.", tool_call_id=tc.id, name=tc.name)
                    )
                break

    # ------------------------------------------------------------------ tour utilisateur
    def run(self, user_input: str, max_steps: int | None = None) -> str:
        """Traite une demande de l'utilisateur. Renvoie la réponse finale de l'agent."""
        max_steps = max_steps or int(self.config.get("max_steps", 40))
        self.checkpoints.begin_turn(user_input[:80])
        content = user_input
        if self.config.get("agent.profiles", True) and not user_input.lstrip().startswith("/"):
            guidance, profiles = guidance_for(user_input)
            content = f"{user_input}\n\n{guidance}"
            if profiles:
                self.ui.on_notice("🧭 Profil : " + ", ".join(p.label for p in profiles), "dim")
        self.turn_request = user_input
        self.messages.append(Message(role="user", content=content))
        self_checked = not self.config.get("agent.self_check", True)
        self._recent_calls.clear()
        nudged = False
        degenerate_retries = 0
        invalid_retries = 0
        try:
            for _ in range(max_steps):
                self.maybe_compact()
                try:
                    self._invalid_call = False
                    resp = self._call_llm()
                except LLMError as exc:
                    if not _is_degenerate(exc) or degenerate_retries >= 2:
                        raise
                    degenerate_retries += 1
                    self.ui.on_notice("⚠  Le modèle s'est mis à se répéter : réponse ignorée, nouvel essai.", "warning")
                    self.messages.append(Message(role="user", content=REPEAT_NUDGE))
                    continue
                msg = resp.message
                self.messages.append(msg)
                if not msg.tool_calls:
                    if self._invalid_call and invalid_retries < 2:
                        invalid_retries += 1
                        self.ui.on_notice("⚠  Appel d'outil illisible (JSON invalide) : le modèle est relancé.", "warning")
                        self.messages.append(Message(role="user", content=INVALID_CALL_NUDGE))
                        continue
                    if not msg.content.strip():
                        if not nudged:
                            nudged = True
                            self.messages.pop()
                            self.messages.append(Message(role="user", content=NUDGE))
                            continue
                        return "(le modèle n'a rien répondu)"
                    if not self_checked and self.checkpoints.turns and self.checkpoints.turns[-1][1]:
                        self_checked = True
                        self.ui.on_notice("🔎 Auto-vérification : relecture de la demande point par point…", "dim")
                        self.messages.append(Message(role="user", content=VERIFY_PROMPT.format(request=user_input)))
                        continue
                    if resp.finish_reason == "length":
                        self.ui.on_notice("⚠ Réponse coupée : limite de tokens ou de contexte atteinte.", "warning")
                    return msg.content
                for call in msg.tool_calls:
                    result = self._execute(call)
                    self.messages.append(
                        Message(role="tool", content=result.content, tool_call_id=call.id, name=call.name)
                    )
                if self._dropped_calls:
                    self.messages[-1].content += (
                        f"\n\nNOTE: your {self._dropped_calls} following tool call(s) were NOT executed. "
                        "Wait for tool results before deciding the next action; call one action at a time."
                    )
                    self._dropped_calls = 0
            self.ui.on_notice(
                f"⏸  Limite de {max_steps} étapes atteinte. Tapez « continue » pour poursuivre.", "warning"
            )
            return ""
        except KeyboardInterrupt:
            self._repair_history()
            self.messages.append(
                Message(role="assistant", content="(Interrupted by the user — waiting for new instructions.)")
            )
            self.ui.on_notice("⏹  Interrompu.", "warning")
            return ""

    # ------------------------------------------------------------------ sessions
    def to_dict(self) -> dict:
        return {
            "model": self.llm.model,
            "workspace": str(self.workspace),
            "tool_mode": self.tool_mode,
            "messages": [m.to_dict() for m in self.messages[1:]],
            "plan": self.ctx.plan,
        }

    def load_dict(self, data: dict) -> None:
        self.messages = [self.messages[0]] + [Message.from_dict(d) for d in data.get("messages", [])]
        self.ctx.plan[:] = data.get("plan") or []
