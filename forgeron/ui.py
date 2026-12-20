"""Interface terminal (rich) et interface silencieuse pour le mode non interactif."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from .tools.base import Tool, ToolResult
from .tools.plan import render_plan


@dataclass
class Approval:
    allow: bool
    always: bool = False
    feedback: str = ""


class AgentUI:
    """Interface minimale (aucun affichage) : base de toutes les interfaces."""

    def on_llm_start(self) -> None: ...
    def on_text(self, chunk: str) -> None: ...
    def on_thinking(self, chunk: str) -> None: ...
    def on_llm_end(self) -> None: ...
    def on_tool_start(self, tool_name: str, description: str, args: dict) -> None: ...
    def on_tool_output(self, line: str) -> None: ...
    def on_tool_end(self, tool_name: str, result: ToolResult) -> None: ...
    def on_plan(self, plan: list[dict]) -> None: ...
    def on_notice(self, text: str, style: str = "info") -> None: ...

    def ask_approval(self, tool: Tool, args: dict, reason: str, preview: str | None) -> Approval:
        return Approval(allow=False, feedback="Action refusée : aucune approbation possible dans ce mode.")


TOOL_ICONS = {
    "read_file": "📄", "list_dir": "📁", "glob_files": "🔎", "grep": "🔎", "search_codebase": "🧭",
    "outline": "🧩", "git": "🌿", "edit_file": "✏️ ", "write_file": "📝", "delete_file": "🗑️ ",
    "run_command": "⚡", "update_plan": "📋", "web_search": "🌐", "fetch_url": "🌐",
    "docs_lookup": "📚", "package_info": "📦", "stackoverflow_search": "💬", "code_search": "🧪",
}
STYLES = {"info": "cyan", "warning": "yellow", "error": "bold red", "success": "green", "dim": "dim"}


class ConsoleUI(AgentUI):
    MAX_OUTPUT_LINES = 30

    def __init__(self, console: Console | None = None, show_thinking: bool = True):
        self.console = console or Console(highlight=False)
        self.show_thinking = show_thinking
        self._status = None
        self._mode: str | None = None  # "text" | "thinking"
        self._last_char = "\n"
        self._output_lines = 0

    # ------------------------------------------------------------------ LLM
    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    def on_llm_start(self) -> None:
        self._mode = None
        self._status = self.console.status("[dim]Le modèle réfléchit…[/dim]", spinner="dots")
        self._status.start()

    def _write(self, chunk: str, style: str | None = None) -> None:
        self.console.print(chunk, end="", style=style, markup=False, highlight=False, soft_wrap=True)
        if chunk:
            self._last_char = chunk[-1]

    def on_thinking(self, chunk: str) -> None:
        self._stop_status()
        if not self.show_thinking:
            if self._mode != "thinking":
                self._status = self.console.status("[dim]Raisonnement en cours…[/dim]", spinner="dots")
                self._status.start()
                self._mode = "thinking"
            return
        if self._mode != "thinking":
            if self._last_char != "\n":
                self._write("\n")
            self._write("💭 ", "dim")
            self._mode = "thinking"
            chunk = chunk.lstrip()
        self._write(chunk, "dim italic")

    def on_text(self, chunk: str) -> None:
        self._stop_status()
        if self._mode != "text":
            if self._mode == "thinking" and self.show_thinking:
                self._write("\n\n")
            chunk = chunk.lstrip("\n")
            if not chunk:
                return
            self._mode = "text"
        self._write(chunk)

    def on_llm_end(self) -> None:
        self._stop_status()
        if self._last_char != "\n":
            self._write("\n")
        self._mode = None

    # ------------------------------------------------------------------ outils
    def on_tool_start(self, tool_name: str, description: str, args: dict) -> None:
        icon = TOOL_ICONS.get(tool_name, "⚙")
        if tool_name == "run_command":
            line = Text.assemble((f"{icon} ", ""), ("$ ", "bold yellow"), (str(args.get("command", "")), "yellow"))
        else:
            line = Text.assemble((f"{icon} ", ""), (tool_name, "bold cyan"), (f"  {description}", "dim"))
        self.console.print(line)
        self._output_lines = 0
        self._last_char = "\n"

    def on_tool_output(self, line: str) -> None:
        self._output_lines += 1
        if self._output_lines <= self.MAX_OUTPUT_LINES:
            self.console.print(Text("  │ " + line.rstrip("\n")[:200], style="dim"))
        elif self._output_lines == self.MAX_OUTPUT_LINES + 1:
            self.console.print(Text("  │ … (sortie complète transmise au modèle)", style="dim"))

    def on_tool_end(self, tool_name: str, result: ToolResult) -> None:
        if result.is_error:
            text = result.content.strip()
            first = result.summary or (text.splitlines()[0] if text else "erreur")
            self.console.print(Text(f"  ✗ {first[:300]}", style="red"))
        else:
            self.console.print(Text(f"  ✓ {result.summary or 'ok'}", style="green"))
            note_idx = result.content.find("⚠ Vérification syntaxique")
            if note_idx >= 0:
                self.console.print(Text("  " + result.content[note_idx:].splitlines()[0], style="yellow"))

    def on_plan(self, plan: list[dict]) -> None:
        self.console.print(Panel(render_plan(plan), title="Plan", border_style="blue", expand=False))

    def on_notice(self, text: str, style: str = "info") -> None:
        self._stop_status()
        self.console.print(Text(text, style=STYLES.get(style, style)))

    def show_markdown(self, text: str) -> None:
        self.console.print(Markdown(text))

    # ------------------------------------------------------------------ approbations
    def show_diff(self, diff: str) -> None:
        if len(diff) > 12000:
            diff = diff[:12000] + "\n… (diff tronqué)"
        self.console.print(Syntax(diff, "diff", theme="ansi_dark", word_wrap=True))

    def ask_approval(self, tool: Tool, args: dict, reason: str, preview: str | None) -> Approval:
        self._stop_status()
        title = f"[bold yellow]Approbation requise[/] — {tool.name}" + (f" ({reason})" if reason else "")
        self.console.rule(title, style="yellow")
        if preview:
            if preview.startswith(("--- ", "@@")) or "\n@@ " in preview:
                self.show_diff(preview)
            else:
                self.console.print(Text(preview, style="bold"))
        else:
            self.console.print(Text(json.dumps(args, ensure_ascii=False, indent=2)[:3000]))
        while True:
            try:
                answer = self.console.input(
                    "[bold]Autoriser ?[/] [green]o[/]ui · [red]n[/]on · [cyan]t[/]oujours · "
                    "[magenta]m[/]essage (refuser en expliquant) > "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                self.console.print()
                return Approval(allow=False, feedback="L'utilisateur a refusé cette action.")
            if answer in ("o", "oui", "y", "yes", ""):
                return Approval(allow=True)
            if answer in ("t", "toujours", "a", "always"):
                return Approval(allow=True, always=True)
            if answer in ("n", "non", "no"):
                return Approval(allow=False, feedback="L'utilisateur a refusé cette action.")
            if answer in ("m", "message"):
                try:
                    msg = self.console.input("[magenta]Votre message pour l'agent > [/]").strip()
                except (EOFError, KeyboardInterrupt):
                    msg = ""
                return Approval(allow=False, feedback=f"L'utilisateur a refusé cette action et dit : {msg}" if msg else "L'utilisateur a refusé cette action.")


class PlainUI(AgentUI):
    """Mode non interactif (forgeron exec) : journal concis sur stderr, réponse finale sur stdout."""

    def __init__(self, verbose: bool = True, auto_approve: bool = False):
        self.verbose = verbose
        self.auto_approve = auto_approve

    def _log(self, text: str) -> None:
        if self.verbose:
            print(text, file=sys.stderr, flush=True)

    def on_text(self, chunk: str) -> None:
        if self.verbose:
            sys.stderr.write(chunk)
            sys.stderr.flush()

    def on_llm_end(self) -> None:
        if self.verbose:
            sys.stderr.write("\n")

    def on_tool_start(self, tool_name: str, description: str, args: dict) -> None:
        self._log(f"[outil] {tool_name} {description}")

    def on_tool_end(self, tool_name: str, result: ToolResult) -> None:
        self._log(f"  -> {'ERREUR ' if result.is_error else ''}{result.summary or result.content[:120]}")

    def on_notice(self, text: str, style: str = "info") -> None:
        self._log(text)

    def ask_approval(self, tool: Tool, args: dict, reason: str, preview: str | None) -> Approval:
        if self.auto_approve and not reason.startswith("commande sensible"):
            return Approval(allow=True)
        self._log(f"[refusé] {tool.name} ({reason}) — relancez avec --mode full-auto pour l'autoriser")
        return Approval(
            allow=False,
            feedback=f"Action refusée automatiquement en mode non interactif ({reason}). Continue sans elle si possible.",
        )
