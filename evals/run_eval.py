"""Banc d'évaluation de Forgeron.

Exemples :
    python -m evals.run_eval --oracle                       # vérifie que les tâches et leurs tests sont valides
    python -m evals.run_eval -m qwen3:4b --workers 3        # évalue un modèle sur les 9 tâches
    python -m evals.run_eval -m qwen2.5-coder:3b --ablation no-recovery
    python -m evals.run_eval --report evals/results/*.json  # tableau comparatif

Chaque tâche est jouée dans un dossier temporaire (dépôt git neuf), en mode full-auto. À la fin, des
tests cachés sont copiés dans le dossier puis exécutés : la tâche est réussie s'ils passent tous.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from forgeron.agent import Agent
from forgeron.config import Config
from forgeron.llm import LLMError, create_client
from forgeron.tools import build_registry
from forgeron.tools.base import ToolError, ToolResult
from forgeron.ui import AgentUI, Approval

from .tasks import TASKS, Task

ROOT = Path(__file__).resolve().parent
DIFFICULTIES = ["facile", "moyen", "difficile"]
WEB_TOOLS = {"web_search", "fetch_url", "docs_lookup", "package_info", "stackoverflow_search", "code_search"}


@dataclass
class Result:
    task: str
    difficulty: str
    category: str
    model: str
    variant: str
    success: bool
    status: str  # ok | échec | timeout | erreur
    seconds: float
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tools: dict[str, int] = field(default_factory=dict)
    web_used: bool = False
    completion_tokens: int = 0
    check_output: str = ""
    answer: str = ""


class EvalUI(AgentUI):
    """Approuve tout (sauf commandes sensibles) et journalise la session dans un fichier."""

    def __init__(self, log_path: Path):
        self.log = open(log_path, "w", encoding="utf-8")
        self.tool_calls = 0
        self.tool_errors = 0
        self.tools: dict[str, int] = {}
        self._lock = threading.Lock()

    def _w(self, text: str) -> None:
        self.log.write(text)
        self.log.flush()

    def on_text(self, chunk: str) -> None:
        self._w(chunk)

    def on_thinking(self, chunk: str) -> None:
        self._w(chunk)

    def on_llm_end(self) -> None:
        self._w("\n")

    def on_tool_start(self, tool_name: str, description: str, args: dict) -> None:
        self.tool_calls += 1
        self.tools[tool_name] = self.tools.get(tool_name, 0) + 1
        self._w(f"\n>>> {tool_name}({description})\n")

    def on_tool_end(self, tool_name: str, result: ToolResult) -> None:
        if result.is_error:
            self.tool_errors += 1
        self._w(f"<<< {'ERREUR ' if result.is_error else ''}{result.content[:1500]}\n")

    def on_notice(self, text: str, style: str = "info") -> None:
        self._w(f"\n[notice] {text}\n")

    def ask_approval(self, tool, args, reason, preview) -> Approval:
        if reason.startswith("commande sensible"):
            self._w(f"[refusé] {reason}\n")
            return Approval(False, feedback=f"Refusé pendant l'évaluation : {reason}")
        return Approval(True)

    def close(self) -> None:
        self.log.close()


# --------------------------------------------------------------------------- ablations
def apply_ablations(names: list[str]) -> None:
    import forgeron.agent as agent_mod
    import forgeron.tools.files as files_mod

    if "no-recovery" in names:  # ne plus récupérer les appels d'outils écrits en texte
        agent_mod.looks_like_tool_call = lambda text: False
    if "no-fuzzy" in names:  # édition exacte uniquement (comportement « naïf »)
        original = files_mod.compute_edit

        def exact_only(content, old, new, replace_all=False):
            if content.count(old) != 1 and not (replace_all and old in content):
                raise ToolError("old_string introuvable ou non unique dans le fichier.")
            return original(content, old, new, replace_all)

        files_mod.compute_edit = exact_only


# --------------------------------------------------------------------------- exécution
def prepare(task: Task, root: Path) -> Path:
    ws = root / task.id
    ws.mkdir(parents=True)
    for rel, content in task.files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    git = ["git", "-c", "user.name=eval", "-c", "user.email=eval@localhost"]
    subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
    subprocess.run(git + ["add", "-A"], cwd=ws, check=True)
    subprocess.run(git + ["commit", "-qm", "départ"], cwd=ws, check=True)
    return ws


def check(task: Task, ws: Path) -> tuple[bool, str]:
    names = []
    for rel, content in task.hidden.items():
        (ws / rel).write_text(content, encoding="utf-8")
        names.append(rel)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", *names],
            cwd=ws, capture_output=True, text=True, timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "tests cachés : délai dépassé"
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out[-1500:]


def oracle_solution(task: Task) -> dict[str, str]:
    if task.id != "M3-versions-web":
        return task.solution
    import urllib.request

    versions = {}
    for name in ("requests", "flask", "numpy"):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=20) as r:
            versions[name] = json.load(r)["info"]["version"]
    return {"versions.py": f"DERNIERES_VERSIONS = {versions!r}\n"}


def run_task(task: Task, args, variant: str, log_dir: Path, tmp_root: Path) -> Result:
    ws = prepare(task, tmp_root)
    started = time.monotonic()
    base = dict(task=task.id, difficulty=task.difficulty, category=task.category,
                model=args.model if not args.oracle else "oracle", variant=variant)

    if args.oracle:
        before_ok, _ = check(task, ws)
        for rel in task.hidden:
            (ws / rel).unlink()
        for rel, content in oracle_solution(task).items():
            (ws / rel).write_text(content, encoding="utf-8")
        ok, out = check(task, ws)
        valid = ok and not before_ok
        return Result(**base, success=valid, status="ok" if valid else ("déjà réussie au départ" if before_ok else "échec"),
                      seconds=time.monotonic() - started, check_output=out)

    overrides = {
        "model": args.model,
        "approval_mode": "full-auto",
        "max_steps": args.max_steps,
        "ollama": {"num_ctx": args.num_ctx},
        "web": {"enabled": "no-web" not in args.ablation},
        "agent": {"profiles": "no-profiles" not in args.ablation, "self_check": "no-selfcheck" not in args.ablation},
    }
    if args.think:
        overrides["think"] = args.think
    config = Config.load(ws, overrides)
    ui = EvalUI(log_dir / f"{task.id}.log")
    ui._w(f"# {task.id} — {args.model} — {variant}\n# {task.prompt}\n\n")
    status, answer = "ok", ""
    counter = {"n": 0}
    agent = None
    try:
        llm = create_client(config)
        deadline = started + args.timeout
        original_chat = llm.chat

        def guarded_chat(*a, **kw):
            if time.monotonic() > deadline:
                raise LLMError("délai de la tâche dépassé")
            counter["n"] += 1
            return original_chat(*a, **kw)

        llm.chat = guarded_chat  # type: ignore[method-assign]
        agent = Agent(config, llm, build_registry(config), ws, ui=ui)
        answer = agent.run(task.prompt)
    except LLMError as exc:
        status = "timeout" if "délai" in str(exc) else "erreur"
        answer = f"[{status}] {exc}"
    except Exception as exc:  # noqa: BLE001
        status, answer = "erreur", f"[erreur] {type(exc).__name__}: {exc}"
    llm_calls = counter["n"]
    tokens = agent.total_completion_tokens if agent else 0
    ok, out = check(task, ws)
    if status == "ok" and not ok:
        status = "échec"
    ui._w(f"\n\n# RÉPONSE FINALE\n{answer}\n\n# TESTS CACHÉS ({'OK' if ok else 'ÉCHEC'})\n{out}\n")
    ui.close()
    return Result(
        **base, success=ok, status="ok" if ok else status, seconds=round(time.monotonic() - started, 1),
        llm_calls=llm_calls, tool_calls=ui.tool_calls, tool_errors=ui.tool_errors, tools=ui.tools,
        web_used=bool(WEB_TOOLS & set(ui.tools)), completion_tokens=tokens, check_output=out, answer=answer[:2000],
    )


# --------------------------------------------------------------------------- rapport
def fmt_time(s: float) -> str:
    return f"{int(s // 60)} min {int(s % 60):02d}" if s >= 60 else f"{s:.0f} s"


def markdown_report(results: list[Result]) -> str:
    runs: dict[str, list[Result]] = {}
    for r in results:
        runs.setdefault(f"{r.model} · {r.variant}", []).append(r)
    lines = ["## Synthèse par difficulté", "", "| configuration | " + " | ".join(DIFFICULTIES) + " | total |",
             "|---|" + "---|" * (len(DIFFICULTIES) + 1)]
    for name, rs in runs.items():
        cells = []
        for d in DIFFICULTIES:
            sub = [r for r in rs if r.difficulty == d]
            cells.append(f"{sum(r.success for r in sub)}/{len(sub)}" if sub else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | **{sum(r.success for r in rs)}/{len(rs)}** |")
    for name, rs in runs.items():
        lines += ["", f"## Détail — {name}", "",
                  "| tâche | difficulté | résultat | durée | appels LLM | outils (erreurs) | web | tokens générés |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: (DIFFICULTIES.index(r.difficulty), r.task)):
            mark = "✅" if r.success else f"❌ {r.status}"
            lines.append(
                f"| {r.task} | {r.difficulty} | {mark} | {fmt_time(r.seconds)} | {r.llm_calls} | "
                f"{r.tool_calls} ({r.tool_errors}) | {'oui' if r.web_used else 'non'} | {r.completion_tokens} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Évaluation de Forgeron sur des tâches de difficulté croissante.")
    p.add_argument("-m", "--model", default="qwen3:4b")
    p.add_argument("--tasks", default="", help="identifiants séparés par des virgules (préfixes acceptés)")
    p.add_argument("--difficulty", choices=DIFFICULTIES)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--timeout", type=int, default=2400, help="secondes par tâche")
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--think", choices=["on", "off", "auto"])
    p.add_argument("--ablation", default="", help="no-recovery,no-fuzzy,no-web,no-profiles,no-selfcheck")
    p.add_argument("--oracle", action="store_true", help="applique les solutions de référence (valide les tâches)")
    p.add_argument("--name", default="", help="nom du run (fichiers de résultats)")
    p.add_argument("--report", nargs="*", help="fusionne des fichiers de résultats JSON en un rapport Markdown")
    args = p.parse_args(argv)

    if args.report is not None:
        results = [Result(**d) for f in args.report for d in json.loads(Path(f).read_text())]
        print(markdown_report(results))
        return 0

    args.ablation = [a for a in args.ablation.split(",") if a]
    apply_ablations(args.ablation)
    variant = "+".join(f"sans {a[3:]}" for a in args.ablation) or "complet"
    tasks = [t for t in TASKS if (not args.difficulty or t.difficulty == args.difficulty)]
    if args.tasks:
        wanted = [w.strip() for w in args.tasks.split(",")]
        tasks = [t for t in tasks if any(t.id.startswith(w) for w in wanted)]
    name = args.name or ("oracle" if args.oracle else f"{args.model.replace(':', '-')}-{variant.replace(' ', '-')}")
    out_dir = ROOT / "results"
    log_dir = out_dir / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="forgeron-eval-"))

    print(f"Évaluation « {name} » : {len(tasks)} tâches, {args.workers} en parallèle", flush=True)
    results: list[Result] = []

    done_dir = log_dir / "done"  # un fichier par tâche terminée : un run interrompu reprend où il en était
    done_dir.mkdir(exist_ok=True)

    def job(t: Task) -> Result:
        saved = done_dir / f"{t.id}.json"
        if saved.exists() and not args.oracle:
            r = Result(**json.loads(saved.read_text()))
            print(f"  ↺ {r.task:<24} déjà fait ({'réussi' if r.success else r.status})", flush=True)
            return r
        r = run_task(t, args, variant, log_dir, tmp_root)
        if not args.oracle:
            saved.write_text(json.dumps(asdict(r), ensure_ascii=False))
        print(f"  {'✅' if r.success else '❌'} {r.task:<24} {r.status:<10} {fmt_time(r.seconds):>10} "
              f"outils={r.tool_calls} erreurs={r.tool_errors}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(job, tasks))
    (out_dir / f"{name}.json").write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1))
    report = markdown_report(results)
    (out_dir / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
