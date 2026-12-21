"""Point d'entrée en ligne de commande : REPL interactif, mode exec, doctor, outils web directs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__
from .agent import Agent, make_web_factory
from .checkpoints import CheckpointManager
from .config import APPROVAL_MODES, Config, data_dir, user_config_path, write_default_config
from .llm import LLMError, OllamaClient, create_client, recommend_model, system_memory_gb
from .llm.base import Message
from .sessions import list_sessions, load_session, new_session_id, save_session
from .tools import build_registry
from .tools.base import ToolContext, ToolError
from .tools.plan import render_plan
from .ui import ConsoleUI, PlainUI
from .utils.files import list_project_files
from .utils.text import truncate_middle

SUBCOMMANDS = {"exec", "doctor", "models", "config", "web", "sessions", "version"}

INIT_PROMPT = """Analyze this repository and create (or update) an AGENTS.md file at its root, to help a coding \
agent work on it efficiently. Explore first (list_dir, read the README and the build/config files). Include: \
purpose of the project, structure (key directories and files), how to install dependencies, build, run, test \
and lint (only commands you verified in the config files), code conventions, and gotchas. Keep it concise \
(under 80 lines). Write it in French."""

REVIEW_PROMPT = """Review the uncommitted changes of this repository (use the git tool: status, diff, diff_staged; \
read surrounding code when needed). Look for bugs, regressions, security issues, edge cases and missing tests. \
Do NOT modify any file. Report findings ordered by severity, each with a file:line reference and a short \
explanation, then a one-line verdict. Answer in French."""

COMMANDS = {
    "/help": "afficher l'aide",
    "/model": "afficher ou changer de modèle (/model qwen2.5-coder:7b)",
    "/models": "lister les modèles installés",
    "/mode": "mode d'approbation : suggest | auto-edit | full-auto",
    "/web": "activer/désactiver l'accès internet (/web on|off)",
    "/think": "raisonnement du modèle : on | off | auto",
    "/undo": "annuler les modifications de fichiers du dernier tour",
    "/diff": "voir toutes les modifications faites pendant la session",
    "/plan": "afficher le plan de travail de l'agent",
    "/context": "utilisation de la fenêtre de contexte",
    "/compact": "résumer la conversation pour libérer du contexte",
    "/clear": "nouvelle conversation",
    "/init": "générer un fichier AGENTS.md décrivant le projet",
    "/review": "faire relire les modifications non commitées",
    "/sessions": "lister les sessions de ce projet",
    "/resume": "reprendre une session (/resume <id>)",
    "/exit": "quitter",
}


# =========================================================================== construction
def _common_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-m", "--model", help="modèle à utiliser (ex. qwen2.5-coder:7b)")
    p.add_argument("--provider", choices=["ollama", "openai"], help="backend : ollama ou serveur compatible OpenAI")
    p.add_argument("--base-url", help="URL d'un serveur compatible OpenAI (llama.cpp, LM Studio…)")
    p.add_argument("--host", help="URL du serveur Ollama")
    p.add_argument("-a", "--approval-mode", choices=APPROVAL_MODES, help="politique d'approbation")
    p.add_argument("--full-auto", action="store_true", help="raccourci pour --approval-mode full-auto")
    p.add_argument("-C", "--cd", metavar="DOSSIER", help="dossier de travail (par défaut : dossier courant)")
    p.add_argument("--no-web", action="store_true", help="désactiver l'accès internet")
    p.add_argument("--num-ctx", type=int, help="taille de la fenêtre de contexte")
    p.add_argument("--think", choices=["on", "off", "auto"], help="raisonnement des modèles qui le supportent")
    p.add_argument("--tool-mode", choices=["auto", "native", "text"], help="appel d'outils natif ou texte")


def _overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    if getattr(args, "model", None):
        o["model"] = args.model
    if getattr(args, "provider", None):
        o["provider"] = args.provider
    if getattr(args, "base_url", None):
        o.setdefault("openai", {})["base_url"] = args.base_url
        o.setdefault("provider", "openai")
    if getattr(args, "host", None):
        o.setdefault("ollama", {})["host"] = args.host
    if getattr(args, "full_auto", False):
        o["approval_mode"] = "full-auto"
    elif getattr(args, "approval_mode", None):
        o["approval_mode"] = args.approval_mode
    if getattr(args, "no_web", False):
        o.setdefault("web", {})["enabled"] = False
    if getattr(args, "num_ctx", None):
        o.setdefault("ollama", {})["num_ctx"] = args.num_ctx
        o.setdefault("openai", {})["context_window"] = args.num_ctx
    if getattr(args, "think", None):
        o["think"] = args.think
    if getattr(args, "tool_mode", None):
        o["tool_mode"] = args.tool_mode
    return o


def _workspace(args: argparse.Namespace) -> Path:
    ws = Path(getattr(args, "cd", None) or os.getcwd()).expanduser().resolve()
    if not ws.is_dir():
        raise SystemExit(f"Dossier introuvable : {ws}")
    return ws


def build_agent(args: argparse.Namespace, ui) -> Agent:
    workspace = _workspace(args)
    config = Config.load(workspace, _overrides(args))
    llm = create_client(config)
    registry = build_registry(config)
    return Agent(config, llm, registry, workspace, ui=ui)


# =========================================================================== REPL
class Repl:
    def __init__(self, agent: Agent, console: Console, session_id: str):
        self.agent = agent
        self.console = console
        self.session_id = session_id
        self.pending_context: list[str] = []
        self._files_cache: tuple[float, list[str]] = (0.0, [])
        self.prompt_session = self._make_prompt_session()

    # ------------------------------------------------------------------ saisie
    def _project_files(self) -> list[str]:
        ts, files = self._files_cache
        if time.time() - ts > 30:
            try:
                files = list_project_files(self.agent.workspace, limit=20000)
            except OSError:
                files = []
            self._files_cache = (time.time(), files)
        return files

    def _make_prompt_session(self):
        if not sys.stdin.isatty():
            return None
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings

        repl = self

        class ForgeronCompleter(Completer):
            def get_completions(self, document, complete_event):
                text = document.text_before_cursor
                if text.startswith("/") and " " not in text:
                    for cmd, desc in COMMANDS.items():
                        if cmd.startswith(text):
                            yield Completion(cmd, start_position=-len(text), display_meta=desc)
                    return
                word = document.get_word_before_cursor(WORD=True)
                if word.startswith("@"):
                    needle = word[1:].lower()
                    count = 0
                    for f in repl._project_files():
                        if needle in f.lower():
                            yield Completion("@" + f, start_position=-len(word))
                            count += 1
                            if count >= 40:
                                break

        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _newline(event):  # Alt+Entrée : nouvelle ligne
            event.current_buffer.insert_text("\n")

        @kb.add("c-j")
        def _newline2(event):  # Ctrl+J : nouvelle ligne
            event.current_buffer.insert_text("\n")

        return PromptSession(
            history=FileHistory(str(data_dir() / "history")),
            completer=ForgeronCompleter(),
            key_bindings=kb,
            complete_while_typing=True,
            bottom_toolbar=self._toolbar,
        )

    def _toolbar(self):
        a = self.agent
        used = max(a.estimated_tokens(), a.last_prompt_tokens)
        pct = used * 100 // max(1, a.context_window)
        web = "on" if a.policy.web_enabled else "off"
        return (
            f" {a.llm.model} · {a.policy.mode} · contexte {pct}% ({used}/{a.context_window}) · web {web}"
            f" · Alt+Entrée = nouvelle ligne · /help "
        )

    def _read(self) -> str | None:
        if self.prompt_session is None:
            try:
                return input("› ")
            except EOFError:
                return None
        from prompt_toolkit.formatted_text import HTML

        try:
            return self.prompt_session.prompt(HTML("<ansicyan><b>› </b></ansicyan>"))
        except KeyboardInterrupt:
            return ""
        except EOFError:
            return None

    # ------------------------------------------------------------------ affichage
    def banner(self) -> None:
        a = self.agent
        info = a.llm.model_info()
        caps = []
        caps.append("outils natifs" if a.tool_mode == "native" else "outils (protocole texte)")
        if info.supports_thinking:
            caps.append("raisonnement")
        web = "activé — DuckDuckGo/SearXNG, StackOverflow, DevDocs, PyPI/npm/crates, Sourcegraph" if a.policy.web_enabled else "désactivé"
        body = Text.assemble(
            ("modèle   ", "dim"), (f"{a.llm.model}", "bold"), (f"  ({a.llm.provider}, {', '.join(caps)}, contexte {a.context_window})\n", "dim"),
            ("dossier  ", "dim"), (f"{a.workspace}\n", ""),
            ("mode     ", "dim"), (f"{a.policy.mode}\n", "bold yellow" if a.policy.mode == "full-auto" else "bold"),
            ("web      ", "dim"), (f"{web}\n", ""),
            ("\n/help pour l'aide · @fichier pour joindre un fichier · !commande pour exécuter · Ctrl+C pour interrompre", "dim"),
        )
        self.console.print(Panel(body, title=f"[bold]⚒  Forgeron {__version__}[/] — agent de code local et libre", border_style="cyan", expand=False))
        if info.context_length and info.context_length < a.context_window:
            self.console.print(
                f"[yellow]⚠ Le modèle ne gère que {info.context_length} tokens de contexte (configuré : {a.context_window}).[/]"
            )

    def help(self) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        for cmd, desc in COMMANDS.items():
            table.add_row(f"[cyan]{cmd}[/]", desc)
        table.add_row("[cyan]@chemin[/]", "joindre le contenu d'un fichier au message")
        table.add_row("[cyan]!commande[/]", "exécuter une commande shell et l'ajouter au contexte")
        table.add_row("[cyan]Alt+Entrée[/]", "nouvelle ligne (message multi-lignes)")
        self.console.print(Panel(table, title="Aide", border_style="blue", expand=False))

    # ------------------------------------------------------------------ boucle
    def run(self, initial_prompt: str | None = None) -> None:
        self.banner()
        if initial_prompt:
            self.submit(initial_prompt)
        while True:
            line = self._read()
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not self.command(line):
                    break
                continue
            if line.startswith("!"):
                self.shell(line[1:].strip())
                continue
            self.submit(line)
        self.console.print("[dim]À bientôt ![/]")

    def submit(self, text: str) -> None:
        text = self.expand_mentions(text)
        if self.pending_context:
            text = "\n\n".join(self.pending_context) + "\n\n" + text
            self.pending_context.clear()
        try:
            self.agent.run(text)
        except LLMError as exc:
            self.console.print(f"[bold red]Erreur du modèle :[/] {escape(str(exc))}")
            # retirer le message utilisateur resté sans réponse
            if self.agent.messages and self.agent.messages[-1].role == "user":
                self.agent.messages.pop()
        self.save()

    def save(self) -> None:
        if len(self.agent.messages) > 1:
            try:
                save_session(self.session_id, self.agent.to_dict())
            except OSError:
                pass

    def expand_mentions(self, text: str) -> str:
        attachments = []
        for m in re.finditer(r"(?<![\w@])@([\w./\\~-]+)", text):
            raw = m.group(1).rstrip(".,;:")
            p = (self.agent.workspace / raw).resolve() if not Path(raw).is_absolute() else Path(raw)
            if p.is_file():
                try:
                    content = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                attachments.append(f'<file path="{raw}">\n{truncate_middle(content, 20000)}\n</file>')
                self.console.print(f"[dim]📎 {escape(raw)} joint ({len(content)} caractères)[/]")
        if attachments:
            text += "\n\nAttached files:\n" + "\n".join(attachments)
        return text

    def shell(self, command: str) -> None:
        if not command:
            return
        try:
            r = subprocess.run(command, shell=True, cwd=self.agent.workspace, capture_output=True, text=True, timeout=600, errors="replace")
            out = (r.stdout + r.stderr).strip()
            code = r.returncode
        except subprocess.TimeoutExpired:
            out, code = "(délai dépassé)", -1
        self.console.print(Text(out or "(aucune sortie)", style="dim"))
        self.console.print(Text(f"[code de sortie : {code}] — sortie ajoutée au contexte du prochain message", style="dim"))
        self.pending_context.append(
            f"I ran `{command}` in the workspace (exit code {code}):\n```\n{truncate_middle(out, 8000)}\n```"
        )

    # ------------------------------------------------------------------ commandes
    def command(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
        a = self.agent
        if cmd in ("/exit", "/quit", "/q"):
            return False
        if cmd == "/help":
            self.help()
        elif cmd == "/model":
            self.cmd_model(arg)
        elif cmd == "/models":
            self.cmd_models()
        elif cmd == "/mode":
            if arg in APPROVAL_MODES:
                a.policy.mode = arg
                self.console.print(f"Mode d'approbation : [bold]{arg}[/]")
            else:
                self.console.print(f"Mode actuel : [bold]{a.policy.mode}[/] (choix : {', '.join(APPROVAL_MODES)})")
        elif cmd == "/web":
            if arg in ("on", "off"):
                a.policy.web_enabled = arg == "on"
                a.config.set("web.enabled", arg == "on")
                a.set_registry(build_registry(a.config))
            self.console.print(f"Accès web : [bold]{'activé' if a.policy.web_enabled else 'désactivé'}[/]")
        elif cmd == "/think":
            if arg in ("on", "off", "auto") and isinstance(a.llm, OllamaClient):
                a.llm.think = arg
            self.console.print(f"Raisonnement : [bold]{getattr(a.llm, 'think', 'n/a')}[/]")
        elif cmd == "/undo":
            actions = a.checkpoints.undo()
            if actions:
                for act in actions:
                    self.console.print(f"[green]↺ {escape(act)}[/]")
                a.messages.append(Message(role="user", content="[Note: the user undid your last file changes with /undo.]"))
                a.messages.append(Message(role="assistant", content="Noted."))
            else:
                self.console.print("Rien à annuler.")
        elif cmd == "/diff":
            diff = a.checkpoints.session_diff(a.workspace)
            if diff:
                ConsoleUI(self.console).show_diff(diff)
            else:
                self.console.print("Aucune modification pendant cette session.")
        elif cmd == "/plan":
            self.console.print(render_plan(a.ctx.plan) if a.ctx.plan else "Aucun plan en cours.")
        elif cmd == "/context":
            used = a.estimated_tokens()
            self.console.print(
                f"Contexte : ~{used} tokens estimés (dernier prompt mesuré : {a.last_prompt_tokens}) "
                f"sur {a.context_window} · {len(a.messages)} messages · {a.total_completion_tokens} tokens générés"
            )
        elif cmd == "/compact":
            if not a.maybe_compact(force=True):
                self.console.print("Rien à compacter pour l'instant.")
        elif cmd == "/clear":
            self.save()
            a.reset()
            a.checkpoints = a.ctx.checkpoints = CheckpointManager()
            self.session_id = new_session_id()
            self.console.print("[dim]Nouvelle conversation.[/]")
        elif cmd == "/init":
            self.submit(INIT_PROMPT)
        elif cmd == "/review":
            self.submit(REVIEW_PROMPT)
        elif cmd == "/sessions":
            self.cmd_sessions()
        elif cmd == "/resume":
            self.cmd_resume(arg)
        else:
            self.console.print(f"Commande inconnue : {cmd} (tapez /help)")
        return True

    def cmd_model(self, name: str) -> None:
        a = self.agent
        if not name:
            info = a.llm.model_info()
            self.console.print(
                f"Modèle : [bold]{a.llm.model}[/] · outils natifs : {info.supports_tools} · "
                f"raisonnement : {info.supports_thinking} · contexte max : {info.context_length or '?'}"
            )
            return
        if isinstance(a.llm, OllamaClient):
            installed = [m.name for m in a.llm.list_models()]
            if name not in installed and f"{name}:latest" not in installed:
                self.console.print(f"[yellow]Modèle non installé.[/] Installez-le avec : [bold]ollama pull {name}[/]")
                return
        a.switch_model(name)
        self.console.print(f"Modèle actif : [bold]{name}[/] (outils {'natifs' if a.tool_mode == 'native' else 'texte'})")

    def cmd_models(self) -> None:
        try:
            models = self.agent.llm.list_models()
        except LLMError as exc:
            self.console.print(f"[red]{escape(str(exc))}[/]")
            return
        table = Table("modèle", "taille", "famille", "paramètres")
        for m in models:
            size = f"{m.size_bytes / 1e9:.1f} Go" if m.size_bytes else "?"
            mark = " ←" if m.name == self.agent.llm.model else ""
            table.add_row(m.name + mark, size, str(m.details.get("family", "")), str(m.details.get("parameter_size", "")))
        self.console.print(table)

    def cmd_sessions(self) -> None:
        sessions = list_sessions(self.agent.workspace)
        if not sessions:
            self.console.print("Aucune session enregistrée pour ce projet.")
            return
        table = Table("id", "date", "modèle", "messages", "titre")
        for s in sessions:
            table.add_row(s.id, time.strftime("%Y-%m-%d %H:%M", time.localtime(s.updated)), s.model, str(s.n_messages), s.title)
        self.console.print(table)

    def cmd_resume(self, session_id: str) -> None:
        if not session_id:
            sessions = list_sessions(self.agent.workspace, limit=1)
            if not sessions:
                self.console.print("Aucune session à reprendre.")
                return
            session_id = sessions[0].id
        try:
            data = load_session(session_id)
        except FileNotFoundError as exc:
            self.console.print(f"[red]{escape(str(exc))}[/]")
            return
        self.agent.load_dict(data)
        self.session_id = session_id
        self.console.print(f"[green]Session {session_id} reprise ({len(data.get('messages', []))} messages).[/]")
        last = next((m for m in reversed(data.get("messages", [])) if m["role"] == "assistant" and m.get("content")), None)
        if last:
            self.console.print(Panel(Markdown(truncate_middle(last["content"], 2000)), title="Dernière réponse", border_style="dim"))


# =========================================================================== sous-commandes
def cmd_exec(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron exec", description="Exécute une tâche sans interaction et affiche la réponse finale.")
    _common_options(p)
    p.add_argument("prompt", nargs="*", help="la tâche (ou « - » pour la lire sur l'entrée standard)")
    p.add_argument("--json", action="store_true", help="sortie JSON (réponse, fichiers modifiés)")
    p.add_argument("-q", "--quiet", action="store_true", help="ne pas journaliser les outils sur stderr")
    args = p.parse_args(argv)
    prompt = " ".join(args.prompt).strip()
    if prompt in ("", "-") and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        p.error("aucune tâche fournie")
    config_mode = Config.load(_workspace(args), _overrides(args)).get("approval_mode")
    ui = PlainUI(verbose=not args.quiet, auto_approve=config_mode == "full-auto")
    try:
        agent = build_agent(args, ui)
        answer = agent.run(prompt)
    except LLMError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({
            "answer": answer,
            "model": agent.llm.model,
            "changed_files": [str(p) for p in agent.checkpoints.changed_files()],
        }, ensure_ascii=False, indent=2))
    else:
        print(answer)
    return 0


def cmd_doctor(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron doctor", description="Vérifie l'installation (modèle local, outils, accès web).")
    _common_options(p)
    args = p.parse_args(argv)
    console = Console()
    workspace = _workspace(args)
    config = Config.load(workspace, _overrides(args))
    table = Table("vérification", "état", "détail", show_lines=False)

    def row(name: str, ok: bool | None, detail: str) -> None:
        mark = "[green]✓[/]" if ok else ("[yellow]~[/]" if ok is None else "[red]✗[/]")
        table.add_row(name, mark, detail)

    row("Python", sys.version_info >= (3, 10), sys.version.split()[0])
    row("Configuration", True, ", ".join(config.sources) or f"valeurs par défaut ({user_config_path()} absent)")
    ram, vram = system_memory_gb()
    suggestion, why = recommend_model(ram, vram)
    mem = f"RAM {ram:.0f} Go" if ram else "RAM inconnue"
    if vram:
        mem += f" · VRAM {vram:.0f} Go"
    row("Mémoire", None if ram is None else True, f"{mem} → modèle conseillé : {suggestion} ({why})")
    try:
        llm = create_client(config)
        if isinstance(llm, OllamaClient):
            row("Ollama", True, f"v{llm.version()} sur {llm.host}")
            installed = [m.name for m in llm.list_models()]
            row("Modèles installés", bool(installed), ", ".join(installed) or f"aucun — ollama pull {suggestion}")
        else:
            models = [m.name for m in llm.list_models()]
            row("Serveur OpenAI-compatible", True, f"{config.get('openai.base_url')} ({len(models)} modèles)")
        info = llm.model_info()
        detail = f"{llm.model} · outils natifs : {info.supports_tools} · raisonnement : {info.supports_thinking}"
        if info.context_length:
            detail += f" · contexte max {info.context_length}"
        row("Modèle choisi", True, detail)
        if info.supports_tools is False:
            row("Appel d'outils", None, "protocole texte utilisé (moins fiable) — préférez un modèle avec « tools »")
    except LLMError as exc:
        row("Modèle local", False, str(exc).splitlines()[0])
    row("ripgrep (rg)", bool(shutil.which("rg")), "recherche rapide" if shutil.which("rg") else "absent : recherche en Python (plus lente)")
    row("git", bool(shutil.which("git")), shutil.which("git") or "absent")

    if config.get("web.enabled", True):
        ctx = ToolContext(workspace, config, CheckpointManager(), web_factory=make_web_factory(config))
        checks = [
            ("Recherche web", "web_search", {"query": "python asyncio gather documentation", "max_results": 3}),
            ("StackOverflow (API)", "stackoverflow_search", {"query": "python list comprehension if else", "max_questions": 1}),
            ("DevDocs", "docs_lookup", {"library": "python", "query": "str.split"}),
            ("PyPI", "package_info", {"name": "requests", "readme": False}),
            ("Sourcegraph", "code_search", {"query": "asyncio.TaskGroup", "language": "python", "max_results": 1}),
        ]
        reg = build_registry(config)
        for label, tool_name, targs in checks:
            tool = reg.get(tool_name)
            try:
                res = tool.run(ctx, **targs)
                row(label, not res.is_error, res.summary or "ok")
            except ToolError as exc:
                row(label, False, str(exc)[:120])
            except Exception as exc:  # noqa: BLE001
                row(label, False, f"{type(exc).__name__}: {exc}"[:120])
    else:
        row("Accès web", None, "désactivé dans la configuration")
    console.print(table)
    return 0


def cmd_models(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron models", description="Liste (ou télécharge) les modèles locaux.")
    _common_options(p)
    p.add_argument("--pull", metavar="MODELE", help="télécharger un modèle Ollama")
    args = p.parse_args(argv)
    console = Console()
    config = Config.load(_workspace(args), _overrides(args))
    config.set("model", config.get("model") or "placeholder")
    llm = create_client(config)
    if args.pull:
        if not isinstance(llm, OllamaClient):
            console.print("--pull n'est disponible qu'avec Ollama.")
            return 1
        last = [""]

        def progress(status: str) -> None:
            if status != last[0]:
                console.print(f"\r{status}", end="")
                last[0] = status

        llm.pull(args.pull, progress)
        console.print(f"\n[green]✓ {args.pull} installé[/]")
        return 0
    try:
        models = llm.list_models()
    except LLMError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        return 1
    table = Table("modèle", "taille", "paramètres", "quantification")
    for m in models:
        size = f"{m.size_bytes / 1e9:.1f} Go" if m.size_bytes else "?"
        table.add_row(m.name, size, str(m.details.get("parameter_size", "")), str(m.details.get("quantization_level", "")))
    console.print(table)
    return 0


def cmd_config(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron config", description="Gère le fichier de configuration.")
    p.add_argument("action", nargs="?", default="show", choices=["show", "init", "path"])
    p.add_argument("--force", action="store_true", help="écraser le fichier existant (init)")
    args = p.parse_args(argv)
    if args.action == "path":
        print(user_config_path())
    elif args.action == "init":
        existed = user_config_path().exists()
        path = write_default_config(force=args.force)
        print(f"{'Déjà présent' if existed and not args.force else 'Créé'} : {path}")
    else:
        config = Config.load(Path.cwd())
        Console().print_json(json.dumps(config.data, ensure_ascii=False))
    return 0


def cmd_web(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron web", description="Utilise directement les outils web de l'agent.")
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("search", help="recherche web")
    s.add_argument("query", nargs="+")
    s = sub.add_parser("fetch", help="lire une page en Markdown")
    s.add_argument("url")
    s.add_argument("--query", default="")
    s = sub.add_parser("so", help="chercher sur StackOverflow")
    s.add_argument("query", nargs="+")
    s.add_argument("--tags", default="")
    s = sub.add_parser("docs", help="documentation officielle (DevDocs)")
    s.add_argument("library")
    s.add_argument("query", nargs="+")
    s = sub.add_parser("pkg", help="informations sur un paquet")
    s.add_argument("name")
    s.add_argument("-e", "--ecosystem", default="pypi")
    s.add_argument("--no-readme", action="store_true")
    s = sub.add_parser("code", help="exemples de code open source (Sourcegraph)")
    s.add_argument("query", nargs="+")
    s.add_argument("--lang", default="")
    args = p.parse_args(argv)
    config = Config.load(Path.cwd())
    ctx = ToolContext(Path.cwd(), config, CheckpointManager(), web_factory=make_web_factory(config))
    reg = build_registry(Config(dict(config.data, web=dict(config.data["web"], enabled=True))))
    mapping = {
        "search": ("web_search", lambda a: {"query": " ".join(a.query)}),
        "fetch": ("fetch_url", lambda a: {"url": a.url, "query": a.query}),
        "so": ("stackoverflow_search", lambda a: {"query": " ".join(a.query), "tags": a.tags}),
        "docs": ("docs_lookup", lambda a: {"library": a.library, "query": " ".join(a.query)}),
        "pkg": ("package_info", lambda a: {"name": a.name, "ecosystem": a.ecosystem, "readme": not a.no_readme}),
        "code": ("code_search", lambda a: {"query": " ".join(a.query), "language": a.lang}),
    }
    tool_name, build = mapping[args.action]
    tool = reg.get(tool_name)
    targs, errors = reg.validate(tool, build(args))
    console = Console()
    if errors:
        console.print("[red]" + "; ".join(errors))
        return 2
    try:
        result = tool.run(ctx, **targs)
    except ToolError as exc:
        console.print(f"[red]Erreur :[/] {escape(str(exc))}")
        return 1
    console.print(Markdown(result.content))
    return 0


def cmd_sessions(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="forgeron sessions", description="Liste les sessions enregistrées.")
    p.add_argument("--all", action="store_true", help="toutes les sessions, pas seulement celles du dossier courant")
    args = p.parse_args(argv)
    sessions = list_sessions(None if args.all else Path.cwd(), limit=50)
    table = Table("id", "date", "modèle", "messages", "dossier", "titre")
    for s in sessions:
        table.add_row(s.id, time.strftime("%Y-%m-%d %H:%M", time.localtime(s.updated)), s.model, str(s.n_messages), s.workspace, s.title)
    Console().print(table)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        sub, rest = argv[0], argv[1:]
        if sub == "version":
            print(f"forgeron {__version__}")
            return 0
        handlers = {
            "exec": cmd_exec, "doctor": cmd_doctor, "models": cmd_models, "config": cmd_config,
            "web": cmd_web, "sessions": cmd_sessions,
        }
        try:
            return handlers[sub](rest)
        except KeyboardInterrupt:
            return 130

    p = argparse.ArgumentParser(
        prog="forgeron",
        description="Forgeron — agent de code local, libre et gratuit, avec accès web.",
        epilog="Sous-commandes : exec, doctor, models, config, web, sessions, version (forgeron <cmd> -h).",
    )
    _common_options(p)
    p.add_argument("--resume", nargs="?", const="last", metavar="ID", help="reprendre une session (la dernière par défaut)")
    p.add_argument("--version", action="version", version=f"forgeron {__version__}")
    p.add_argument("prompt", nargs="*", help="première demande (optionnelle)")
    args = p.parse_args(argv)

    console = Console(highlight=False)
    try:
        config_preview = Config.load(_workspace(args), _overrides(args))
    except ValueError as exc:
        console.print(f"[red]Configuration invalide :[/] {escape(str(exc))}")
        return 2
    ui = ConsoleUI(console, show_thinking=bool(config_preview.get("ui.show_thinking", True)))
    try:
        agent = build_agent(args, ui)
    except LLMError as exc:
        console.print(f"[bold red]Impossible de démarrer le modèle :[/] {escape(str(exc))}")
        console.print("Lancez [bold]forgeron doctor[/] pour diagnostiquer l'installation.")
        return 1
    repl = Repl(agent, console, new_session_id())
    if args.resume:
        repl.cmd_resume("" if args.resume == "last" else args.resume)
    try:
        repl.run(" ".join(args.prompt).strip() or None)
    except KeyboardInterrupt:
        console.print("\n[dim]À bientôt ![/]")
    finally:
        repl.save()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
