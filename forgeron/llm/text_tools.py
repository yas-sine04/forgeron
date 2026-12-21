"""Protocole d'appel d'outils en texte, pour les modèles sans « tool calling » natif.

Le modèle écrit :

    <tool_call>
    {"name": "read_file", "arguments": {"path": "main.py"}}
    </tool_call>

Le parseur est volontairement tolérant : blocs ```json, JSON nu, clés « parameters »
au lieu de « arguments », guillemets simples, virgules finales… Les petits modèles
locaux font souvent ce genre d'écarts.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Iterable

from .base import Message, ToolCall

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
FENCE_RE = re.compile(r"```(?:json|tool_call|tool)?\s*\n(.*?)```", re.DOTALL)


def render_tools_prompt(tools: list[dict]) -> str:
    lines = [
        "# Tool calling protocol",
        "You can call tools. To call a tool, output a block exactly like this (one block per call, valid JSON):",
        "<tool_call>",
        '{"name": "<tool name>", "arguments": {<arguments as JSON>}}',
        "</tool_call>",
        "You may emit several <tool_call> blocks in one reply. After your tool calls, STOP and wait: "
        "the results will be sent back to you inside <tool_result> blocks. Never write <tool_result> yourself.",
        "When the task is complete, answer normally without any <tool_call> block.",
        "",
        "# Available tools",
    ]
    for t in tools:
        fn = t.get("function", t)
        params = fn.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required", []))
        lines.append(f"## {fn['name']}")
        lines.append(fn.get("description", "").strip())
        if props:
            lines.append("Arguments:")
            for pname, spec in props.items():
                typ = spec.get("type", "any")
                if "enum" in spec:
                    typ += " (one of: " + ", ".join(map(str, spec["enum"])) + ")"
                flag = "required" if pname in required else "optional"
                desc = spec.get("description", "")
                lines.append(f"- {pname} ({typ}, {flag}): {desc}")
        lines.append("")
    return "\n".join(lines)


def _fix_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r",\s*([}\]])", r"\1", text)  # virgules finales
    return text


def _close_brackets(text: str) -> str | None:
    """Ferme les accolades/crochets manquants en fin de JSON (les petits modèles oublient souvent les
    derniers `}}` ou les remplacent par `)`). Renvoie None si la chaîne de caractères n'est pas terminée."""
    text = text.rstrip().rstrip(")").rstrip()
    stack: list[str] = []
    in_str = escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
    if in_str or not stack:
        return None
    return text + "".join(reversed(stack))


def _repairs(candidate: str, tail: str) -> list[str]:
    out = [candidate, _fix_json(candidate)]
    # Triple guillemets Python copiés tels quels dans une chaîne JSON (docstrings) : jamais valides en JSON.
    if '"""' in candidate:
        out.append(_fix_json(candidate.replace('"""', '\\"\\"\\"')))
    closed = _close_brackets(tail)
    if closed:
        out.append(closed)
        if '"""' in closed:
            out.append(closed.replace('"""', '\\"\\"\\"'))
    return out


def _loads_lenient(text: str):
    text = text.strip()
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0:
        return None
    candidate = text[start : end + 1] if end > start else text[start:]
    tail = re.sub(r"\s*```\s*$", "", text[start:])
    for attempt in _repairs(candidate, tail):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass
    try:  # syntaxe Python (True/False/None, guillemets simples)
        value = ast.literal_eval(candidate)
        if isinstance(value, dict):
            return value
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    return None


def _scan_json_objects(text: str) -> list[tuple[int, int, object]]:
    """Trouve tous les objets JSON de premier niveau dans un texte : (début, fin, objet)."""
    decoder = json.JSONDecoder()
    out: list[tuple[int, int, object]] = []
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        out.append((i, end, obj))
        i = end


def _to_call(obj, known: set[str] | None) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):  # format OpenAI
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str):
        return None
    if known is not None and name not in known:
        return None
    args = obj.get("arguments", obj.get("parameters", obj.get("args", obj.get("input", {}))))
    if isinstance(args, str):
        parsed = _loads_lenient(args)
        args = parsed if isinstance(parsed, dict) else {"__raw__": args}
    if not isinstance(args, dict):
        args = {}
    return ToolCall(name=name, arguments=args)


def parse_tool_calls(text: str, known_tools: Iterable[str] | None = None) -> tuple[str, list[ToolCall]]:
    """Extrait les appels d'outils d'un texte. Renvoie (texte nettoyé, appels)."""
    known = set(known_tools) if known_tools is not None else None
    calls: list[ToolCall] = []

    if "<tool_call>" in text:
        for block in TOOL_CALL_RE.findall(text):
            obj = _loads_lenient(block)
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                call = _to_call(item, known)
                if call:
                    calls.append(call)
        clean = TOOL_CALL_RE.sub("", text).strip()
        return clean, calls

    # Objets JSON nus ou dans des blocs ```json (souvent plusieurs à la suite chez les petits modèles)
    spans: list[tuple[int, int]] = []
    for start, end, obj in _scan_json_objects(text):
        call = _to_call(obj, known)
        if call:
            calls.append(call)
            spans.append((start, end))
    if not calls:
        # Dernier recours : un seul appel au JSON abîmé (accolades manquantes, triples guillemets…)
        body = FENCE_RE.search(text)
        fenced = body.group(1) if body else None
        if fenced is None and text.lstrip().startswith("```"):
            fenced = re.sub(r"^\s*```\w*\s*", "", text)
        source = fenced if fenced is not None else text
        call = _to_call(_loads_lenient(source), known)
        if call is None:
            return text, []
        prefix = text[: text.find("```")] if fenced is not None else text[: text.find("{")]
        return prefix.strip(), [call]
    clean_parts, pos = [], 0
    for start, end in spans:
        clean_parts.append(text[pos:start])
        pos = end
    clean_parts.append(text[pos:])
    clean = "".join(clean_parts)
    clean = re.sub(r"```(?:json|tool_call|tool)?\s*```", "", clean)  # blocs de code devenus vides
    return clean.strip(), calls


INVALID_CALL_NUDGE = (
    "Your last message looks like a tool call but it is not valid JSON, so NOTHING was executed. "
    "Send the tool call again as ONE valid JSON object: escape double quotes inside strings as \\\" "
    "and newlines as \\n, and close every brace."
)


def looks_like_tool_call(text: str) -> bool:
    return "<tool_call>" in text or (
        '"name"' in text and any(k in text for k in ('"arguments"', '"parameters"', '"args"'))
    )


def to_text_protocol(messages: list[Message]) -> list[Message]:
    """Convertit une conversation « native » vers le protocole texte."""
    out: list[Message] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            blocks = [
                "<tool_call>\n" + json.dumps({"name": tc.name, "arguments": tc.arguments}, ensure_ascii=False) + "\n</tool_call>"
                for tc in m.tool_calls
            ]
            content = (m.content + "\n" if m.content else "") + "\n".join(blocks)
            out.append(Message(role="assistant", content=content))
        elif m.role == "tool":
            block = f'<tool_result name="{m.name}">\n{m.content}\n</tool_result>'
            # Regrouper les résultats consécutifs dans un seul message utilisateur
            if out and out[-1].role == "user" and out[-1].content.startswith("<tool_result"):
                out[-1] = Message(role="user", content=out[-1].content + "\n" + block)
            else:
                out.append(Message(role="user", content=block))
        else:
            out.append(Message(role=m.role, content=m.content))
    return out


class ToolCallStreamFilter:
    """Masque les appels d'outils écrits en texte pendant l'affichage en streaming.

    - blocs <tool_call>…</tool_call> : masqués au fil de l'eau ;
    - réponse qui commence par « { » ou « ```json » : retenue jusqu'à la fin, puis affichée
      seulement si ce n'était pas un appel d'outil.
    """

    OPEN, CLOSE = "<tool_call>", "</tool_call>"
    HOLD_PREFIXES = ("{", "```json", "```tool")

    def __init__(self, sink):
        self.sink = sink
        self.inside = False
        self.buffer = ""
        self._decided = False
        self._head = ""
        self._holding = False
        self._held = ""

    def feed(self, chunk: str) -> None:
        if not self._decided:
            self._head += chunk
            start = self._head.lstrip()
            if not start:
                return
            starts = any(start.startswith(p) for p in self.HOLD_PREFIXES)
            if not starts and any(p.startswith(start) for p in self.HOLD_PREFIXES):
                return  # début ambigu (ex. « `` ») : attendre la suite
            self._decided = True
            self._holding = starts
            chunk, self._head = self._head, ""
        if self._holding:
            self._held += chunk
            return
        self._feed(chunk)

    def _feed(self, chunk: str) -> None:
        self.buffer += chunk
        while self.buffer:
            tag = self.CLOSE if self.inside else self.OPEN
            idx = self.buffer.find(tag)
            if idx >= 0:
                if not self.inside:
                    self.sink(self.buffer[:idx])
                self.buffer = self.buffer[idx + len(tag):]
                self.inside = not self.inside
                continue
            keep = 0
            for k in range(1, len(tag)):
                if self.buffer.endswith(tag[:k]):
                    keep = k
            cut = len(self.buffer) - keep
            if not self.inside:
                self.sink(self.buffer[:cut])
            self.buffer = self.buffer[cut:]
            break

    def flush(self) -> None:
        if not self._decided and self._head:
            self._decided = True
            self._feed(self._head)
            self._head = ""
        if self._holding:
            self._holding = False
            if not looks_like_tool_call(self._held):
                self._feed(self._held)
            self._held = ""
        if not self.inside and self.buffer:
            self.sink(self.buffer)
        self.buffer = ""
