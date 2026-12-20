# Instructions pour les agents qui travaillent sur Forgeron

Forgeron est un agent de code local (Python 3.10+) : CLI interactive, boucle d'agent, clients LLM
locaux (Ollama, serveurs compatibles OpenAI) et outils (fichiers, shell, git, web).

## Commandes

- Installer en mode développement : `pip install -e ".[dev]"`
- Tests (sans réseau ni modèle) : `pytest -q`
- Vérifier l'installation réelle (Ollama + web) : `forgeron doctor`
- Essayer un outil web sans LLM : `forgeron web docs python asyncio.gather`

## Structure

- `forgeron/agent.py` : boucle LLM → outils → LLM. Toute logique de tour (approbations, compaction,
  détection de boucles, récupération des appels écrits en texte) vit ici.
- `forgeron/tools/` : un outil = une classe `Tool` (nom, description en anglais pour le modèle,
  schéma JSON, `kind` ∈ read/write/exec/web/meta, `run()`, `preview()` optionnel). L'enregistrer
  dans `tools/__init__.py`.
- `forgeron/llm/` : clients. Les deux clients streament et renvoient un `LLMResponse`.
- `forgeron/web/` : `WebClient` (cache SQLite, réessais), conversion HTML → Markdown, moteurs.

## Conventions

- Messages, docstrings et commentaires en français ; descriptions d'outils et prompt système en
  anglais (meilleurs résultats avec les modèles locaux).
- Un outil signale une erreur attendue en levant `ToolError` (le message est renvoyé au modèle).
- Toute modification de fichier passe par `ctx.checkpoints.record(path)` AVANT l'écriture (/undo).
- Les tests n'utilisent jamais le réseau : `httpx.MockTransport` pour le web, `ScriptedLLM` pour le modèle.
- Aucune dépendance payante ou propriétaire : tout doit fonctionner sans clé d'API.
