"""Profils de tâche : consignes spécialisées ajoutées selon le type de demande.

Un seul modèle est chargé ; seul le « mode d'emploi » change. Le routage est volontairement simple
(mots-clés pondérés, sans appel au LLM) : il ne coûte ni mémoire ni temps, et reste prévisible.
Les consignes ciblent les erreurs réellement observées avec les petits modèles locaux pendant
l'évaluation (evals/) : noms de colonnes ou de fonctions inventés, signature non respectée,
cas limites oubliés, code jamais exécuté.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    keywords: tuple[str, ...]
    guidance: str


PROFILES: list[Profile] = [
    Profile(
        "ml", "apprentissage automatique",
        ("réseau de neurones", "reseau de neurones", "neural", "classifi", "régression", "regression",
         "machine learning", "apprentissage", "entraîn", "entrain", "sklearn", "scikit", "pytorch", "torch",
         "tensorflow", "keras", "dataset", "précision", "accuracy", "modèle prédictif", "mlp", "embedding"),
        "- Inspect the data FIRST (read the header and a few rows of the CSV/JSON): use the exact column names "
        "that exist in the file, never guessed ones.\n"
        "- Check which libraries are installed (`python -c \"import sklearn\"`); install missing ones with pip.\n"
        "- Expose EXACTLY the API the user asked for (module-level function vs method, names, return types).\n"
        "- Run the training script and print the metric; keep a held-out split to measure it honestly.\n"
        "- Fix the seed (random_state) so results are reproducible.",
    ),
    Profile(
        "algo", "algorithmique",
        ("dijkstra", "graphe", "graph", "arbre", "tree", "tri ", "sort", "récursi", "recursi", "dynamique",
         "dynamic programming", "chemin", "path", "bfs", "dfs", "complexité", "complexity", "palindrome",
         "fibonacci", "algorithme", "algorithm", "permutation", "matrice", "matrix", "binaire", "binary"),
        "- Before coding, list every rule and edge case of the specification (empty input, missing key, "
        "negative values, unreachable nodes, duplicates, bounds) and the exact exception types to raise.\n"
        "- Write small tests for each edge case, then implement, then run the tests.\n"
        "- Respect the exact function name, parameters and return format from the specification.",
    ),
    Profile(
        "web", "développement web",
        ("html", "css", "javascript", "typescript", "react", "vue", "svelte", "angular", "frontend",
         "front-end", "backend", "api rest", "rest api", "endpoint", "flask", "django", "fastapi", "express",
         "node", "route", "site web", "website", "page web", "http"),
        "- Frameworks change often: check the current API with docs_lookup or package_info before writing code "
        "that depends on a version.\n"
        "- Follow the project's existing structure, routing and naming conventions.\n"
        "- Validate inputs and return proper HTTP status codes; never hard-code secrets.\n"
        "- Start the app or run its tests to verify (stop any server you start).",
    ),
    Profile(
        "bugfix", "correction de bug",
        ("bug", "erreur", "error", "exception", "traceback", "échoue", "echoue", "fail", "crash", "plante",
         "ne marche pas", "doesn't work", "broken", "cassé", "faux", "wrong", "symptôme", "signal"),
        "- Reproduce first: run the failing test or command and read the full error.\n"
        "- Find the root cause (there may be several bugs, in several files) before editing.\n"
        "- Make the minimal fix, then re-run the same command to prove it is fixed, plus the whole test suite.\n"
        "- If no test reproduces the problem, write one.",
    ),
    Profile(
        "cli", "outil en ligne de commande",
        ("argparse", "click", "typer", "cli", "ligne de commande", "command line", "sous-commande",
         "subcommand", "stdout", "stderr", "code de sortie", "exit code"),
        "- Keep backward compatibility of existing commands and data files.\n"
        "- Respect the exact output format, exit codes and stderr/stdout split that were asked for.\n"
        "- Run the CLI with a few real arguments (including an invalid one) to check it.",
    ),
]

GENERAL = (
    "- First, restate the user's explicit requirements as a checklist with update_plan "
    "(file names, function names and signatures, formats, behaviours, edge cases).\n"
    "- Run what you write. Before your final answer, re-read the request and check every item."
)


def _score(text: str, profile: Profile) -> int:
    return sum(1 for k in profile.keywords if k in text)


def route(request: str, max_profiles: int = 2) -> list[Profile]:
    """Choisit les profils pertinents pour une demande (au plus `max_profiles`)."""
    text = " " + re.sub(r"\s+", " ", request.lower()) + " "
    scored = [(s, p) for p in PROFILES if (s := _score(text, p)) > 0]
    scored.sort(key=lambda sp: -sp[0])
    return [p for _, p in scored[:max_profiles]]


def guidance_for(request: str) -> tuple[str, list[Profile]]:
    """Bloc de consignes à joindre à la demande de l'utilisateur."""
    profiles = route(request)
    parts = ["[Forgeron — working method for this task]", GENERAL]
    for p in profiles:
        parts.append(f"{p.label.capitalize()} :\n{p.guidance}")
    return "\n".join(parts), profiles


VERIFY_PROMPT = (
    "[Forgeron — self-check before finishing]\n"
    "You modified files during this task. Before giving your final answer, verify your work against the "
    "ORIGINAL request below, point by point:\n"
    "1. List every explicit requirement (file names, function/class names, signatures, module-level vs "
    "method, output formats, error handling, edge cases, tests to write).\n"
    "2. Re-read the files you changed and check each requirement against the ACTUAL code.\n"
    "3. Run the code or the tests one more time.\n"
    "Fix anything missing or wrong with tools. When everything is satisfied, give the final answer.\n\n"
    "Original request:\n{request}"
)
