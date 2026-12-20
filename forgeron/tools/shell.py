"""Exécution de commandes shell (tests, build, linters, scripts…)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time

from ..utils.text import truncate_middle
from .base import Tool, ToolContext, ToolError, ToolResult


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(0.3)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


class RunCommand(Tool):
    name = "run_command"
    kind = "exec"
    description = (
        "Run a shell command in the workspace and return its combined stdout/stderr and exit code. "
        "Use it to run tests, builds, linters, package managers or scripts. Commands are "
        "non-interactive (no stdin): pass flags like -y. Avoid long-running servers."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run."},
            "timeout": {"type": "integer", "description": "Timeout in seconds. Default 120, max 1800."},
            "cwd": {"type": "string", "description": "Working directory relative to the workspace. Default: root."},
        },
        "required": ["command"],
    }

    def preview(self, ctx: ToolContext, args: dict) -> str | None:
        return f"$ {args['command']}"

    def run(self, ctx: ToolContext, command: str, timeout: int = 120, cwd: str = "") -> ToolResult:
        workdir = ctx.resolve(cwd) if cwd else ctx.workspace
        if not workdir.is_dir():
            raise ToolError(f"Dossier introuvable : {cwd}")
        timeout = max(1, min(int(timeout), 1800))
        env = os.environ.copy()
        env.update({
            "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "NO_COLOR": "1",
            "PYTHONUNBUFFERED": "1", "GIT_TERMINAL_PROMPT": "0", "DEBIAN_FRONTEND": "noninteractive",
        })
        kwargs: dict = {}
        if os.name != "nt":
            kwargs["start_new_session"] = True
            if shutil.which("bash"):
                kwargs["executable"] = shutil.which("bash")
        proc = subprocess.Popen(
            command, shell=True, cwd=workdir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs,
        )
        sink = ctx.state.get("command_output_sink")
        chunks: list[str] = []

        def reader() -> None:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace")
                chunks.append(line)
                if sink:
                    try:
                        sink(line)
                    except Exception:  # l'affichage ne doit jamais casser l'exécution
                        pass

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        timed_out = False
        started = time.monotonic()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
        except KeyboardInterrupt:
            _kill_tree(proc)
            raise
        thread.join(timeout=5)
        elapsed = time.monotonic() - started
        output = "".join(chunks)
        limit = int(ctx.config.get("context.max_tool_output_chars", 12000))
        output = truncate_middle(output.strip("\n"), limit) if output.strip() else "(aucune sortie)"
        code = proc.returncode
        status = f"[délai de {timeout}s dépassé : processus arrêté]" if timed_out else f"[code de sortie : {code}]"
        summary = f"{'timeout' if timed_out else f'code {code}'} en {elapsed:.1f}s"
        return ToolResult(f"$ {command}\n{output}\n{status}", is_error=timed_out or code != 0, summary=summary)
