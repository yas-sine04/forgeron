# ⚒ Forgeron

**Un agent de code autonome qui tourne entièrement sur votre machine, avec des modèles open source, sans aucune clé d'API payante, et qui a accès à internet pour consulter la documentation, StackOverflow, les registres de paquets et du code open source pendant qu'il travaille.**

Forgeron lit votre projet, planifie, modifie les fichiers, lance les tests, lit les erreurs, et va chercher sur le web ce qu'il ne sait pas : signature exacte d'une fonction, dernière version d'une bibliothèque, cause d'un message d'erreur, exemple d'utilisation réel d'une API.

```
› Les tests échouent depuis la mise à jour de pydantic, corrige-les

📦 package_info  name='pydantic'
  ✓ pypi:pydantic
💬 stackoverflow_search  query="pydantic v2 'Config' class deprecated model_config"
  ✓ 3 questions
⚡ $ pytest -q
  │ FAILED tests/test_models.py::test_user - AttributeError: ...
✏️  edit_file  path='app/models.py', old_string=<84 car.>, new_string=<71 car.>
  ✓ Fichier modifié : app/models.py (+3 −4)
⚡ $ pytest -q
  ✓ code 0 en 2.1s
J'ai migré `class Config` vers `model_config = ConfigDict(...)` (pydantic 2) ...
```

## Pourquoi Forgeron ?

| | |
|---|---|
| 🆓 **100 % gratuit** | Modèles locaux via [Ollama](https://ollama.com), llama.cpp, LM Studio, vLLM… Aucun abonnement, aucune clé payante. |
| 🔒 **Local** | Votre code ne quitte jamais votre machine (seules les *requêtes de recherche* partent sur le web, et vous pouvez couper l'accès avec `--no-web`). |
| 🌐 **Connecté** | 6 outils web gratuits : recherche web, lecture de pages, documentation officielle (DevDocs), StackOverflow, registres de paquets, recherche de code open source. |
| 🛡️ **Sûr** | Modes d'approbation (`suggest` / `auto-edit` / `full-auto`), diff affiché avant chaque modification, commandes dangereuses toujours confirmées, `/undo` illimité. |
| 🧠 **Robuste avec les petits modèles** | Édition tolérante (espaces, indentation, numéros de ligne recopiés), protocole d'outils texte pour les modèles sans *tool calling*, correction des arguments, détection de boucles, vérification syntaxique automatique, compaction du contexte. |

## Installation

### 1. Un modèle local (gratuit)

Installez [Ollama](https://ollama.com/download), puis téléchargez un modèle qui sait coder **et** appeler des outils :

```bash
ollama pull qwen2.5-coder:7b
```

| Votre machine | Modèles conseillés |
|---|---|
| 8 Go de RAM, pas de GPU | `qwen2.5-coder:3b`, `qwen3:4b` (pour essayer ; capacités limitées) |
| 16 Go de RAM ou GPU 8 Go | `qwen2.5-coder:7b`, `qwen3:8b` |
| 32 Go de RAM ou GPU 16–24 Go | `qwen3-coder:30b` (MoE, rapide), `devstral:24b`, `gpt-oss:20b`, `qwen2.5-coder:14b` |
| 64 Go+ ou gros GPU | `qwen2.5-coder:32b`, `qwen3:32b` |

Si `model` n'est pas configuré, Forgeron choisit automatiquement le meilleur modèle installé.

### 2. Forgeron

```bash
git clone https://github.com/yas-sine04/forgeron.git && cd forgeron
pip install -e .          # ou : pipx install .
forgeron doctor           # vérifie le modèle, les outils et l'accès web
```

Python 3.10+ est requis. `ripgrep` (`rg`) est recommandé pour des recherches rapides, mais facultatif.

## Utilisation

```bash
cd mon-projet
forgeron                                   # session interactive
forgeron "ajoute une route /health à l'API"   # session interactive avec une première demande
forgeron exec "corrige les tests qui échouent" --full-auto   # non interactif (scripts, CI)
forgeron --resume                          # reprendre la dernière session de ce dossier
```

Options utiles : `-m qwen3-coder:30b` (modèle), `-a suggest|auto-edit|full-auto` (approbations), `-C dossier`, `--no-web`, `--num-ctx 32768`, `--think on|off`.

### Dans la session

| Saisie | Effet |
|---|---|
| `@src/app.py` | joint le contenu du fichier au message (complétion avec Tab) |
| `!pytest -x` | exécute une commande et ajoute sa sortie au contexte du prochain message |
| `Alt+Entrée` | nouvelle ligne (message multi-lignes) |
| `Ctrl+C` | interrompt le modèle ou la commande en cours |
| `/undo` | annule les modifications de fichiers du dernier tour |
| `/diff` | toutes les modifications de la session |
| `/model [nom]`, `/models` | changer de modèle à chaud / lister les modèles |
| `/mode [suggest\|auto-edit\|full-auto]` | changer la politique d'approbation |
| `/web on\|off`, `/think on\|off` | accès internet, raisonnement du modèle |
| `/init` | génère un `AGENTS.md` décrivant le projet |
| `/review` | relecture des modifications non commitées |
| `/compact`, `/context` | résumer la conversation, voir l'occupation du contexte |
| `/plan`, `/sessions`, `/resume <id>`, `/clear` | plan en cours, historique, nouvelle conversation |

### Modes d'approbation

| Mode | Lecture & web | Écriture de fichiers | Commandes |
|---|---|---|---|
| `suggest` | libre | **demandée** (diff affiché) | **demandée** |
| `auto-edit` *(défaut)* | libre | libre dans le projet | demandée, sauf lecture seule (`ls`, `git diff`…) |
| `full-auto` | libre | libre dans le projet | libres |

Dans tous les modes : écrire **hors** du dossier du projet et lancer une commande sensible (`rm -r`, `sudo`, `git push`, `git reset --hard`, `curl … | sh`, publication de paquet…) demandent toujours confirmation. À chaque demande, vous pouvez répondre **o**ui, **n**on, **t**oujours (pour la session) ou **m**essage (refuser en expliquant à l'agent quoi faire à la place).

## Les outils de l'agent

**Projet local**

| Outil | Rôle |
|---|---|
| `read_file`, `list_dir`, `glob_files` | lire et explorer (respecte `.gitignore`) |
| `grep` | recherche par regex (ripgrep, ou Python en secours) |
| `search_codebase` | recherche « par concept » dans tout le projet (BM25, comprend `snake_case`/`camelCase`) |
| `outline` | plan d'un fichier : classes, fonctions, méthodes avec numéros de ligne |
| `edit_file`, `write_file`, `delete_file` | modifications, avec diff, points de restauration et vérification syntaxique (Python, JSON, TOML, YAML, JS, shell…) |
| `run_command` | tests, build, linters… (sortie en direct, délai max, arrêt propre) |
| `git` | status, diff, log, show, blame (lecture seule) |
| `update_plan` | plan de travail affiché à l'utilisateur |

**Internet (gratuit, sans clé)**

| Outil | Source |
|---|---|
| `web_search` | [SearXNG](https://docs.searxng.org/) (si configuré) puis DuckDuckGo |
| `fetch_url` | n'importe quelle page convertie en Markdown propre ; avec `query`, ne renvoie que les passages pertinents ; les liens GitHub sont convertis en fichiers bruts |
| `docs_lookup` | documentation officielle via [DevDocs](https://devdocs.io) : 800+ docsets (Python, JS, Node, React, Django, Rust, Go, PostgreSQL…) |
| `stackoverflow_search` | API StackExchange : questions **et** meilleures réponses (code inclus), avec repli sur la recherche web si le quota est épuisé |
| `package_info` | PyPI, npm, crates.io, RubyGems, Go, Packagist : dernière version, dates, dépendances, README |
| `code_search` | exemples d'utilisation réels dans les dépôts open source ([Sourcegraph](https://sourcegraph.com/search)) |

Toutes les réponses web sont mises en cache (SQLite, `~/.cache/forgeron/web.sqlite`) pour aller plus vite et économiser les quotas. Le contenu web est traité comme une donnée non fiable : le prompt système interdit au modèle d'en suivre les instructions.

Vous pouvez aussi utiliser ces outils directement :

```bash
forgeron web docs python asyncio.gather
forgeron web so "TypeError: 'NoneType' object is not subscriptable" --tags python
forgeron web pkg react -e npm
forgeron web code "asyncio.TaskGroup" --lang python
forgeron web fetch https://fastapi.tiangolo.com/tutorial/dependencies/ --query "yield"
forgeron web search "rust axum middleware example"
```

### Recherche web plus fiable : SearXNG (optionnel)

DuckDuckGo peut limiter les requêtes automatisées. Pour une recherche illimitée, lancez votre propre méta-moteur libre :

```bash
docker run -d -p 8888:8080 --name searxng searxng/searxng
# activez le format JSON : ajoutez « - json » sous search.formats dans settings.yml du conteneur
```

puis dans la configuration : `searxng_url = "http://localhost:8888"`.

## Autres backends (toujours gratuits)

Tout serveur compatible OpenAI fonctionne :

```bash
# llama.cpp
llama-server -m qwen2.5-coder-7b-instruct-q4_k_m.gguf --jinja -c 16384 --port 8080
forgeron --provider openai --base-url http://localhost:8080/v1

# LM Studio (serveur local activé)
forgeron --provider openai --base-url http://localhost:1234/v1 -m qwen2.5-coder-7b-instruct
```

Si le modèle ne gère pas l'appel d'outils natif, Forgeron bascule automatiquement sur un protocole texte (`<tool_call>{…}</tool_call>`) ; vous pouvez le forcer avec `--tool-mode text`.

## Configuration

`forgeron config init` crée `~/.config/forgeron/config.toml` (commenté). Un projet peut avoir son propre `.forgeron/config.toml`. Priorité : défauts < utilisateur < projet < variables d'environnement (`FORGERON_MODEL`, `OLLAMA_HOST`, `FORGERON_SEARXNG_URL`, `STACKEXCHANGE_KEY`…) < options de ligne de commande.

Clés principales : `model`, `provider`, `approval_mode`, `max_steps`, `max_output_tokens`, `ollama.num_ctx` (taille du contexte — **augmentez-la** si votre machine le permet, 16 384 par défaut), `web.engines`, `web.searxng_url`, `context.max_tool_output_chars`, `tools.disabled`.

### Instructions de projet

Comme pour Codex, placez un `AGENTS.md` à la racine du projet (ou `FORGERON.md`, `.forgeron/instructions.md`) : commandes de test, conventions, pièges à éviter. Forgeron l'ajoute à son prompt système. `/init` le génère pour vous.

## Architecture

```
forgeron/
├── cli.py            REPL (prompt_toolkit), sous-commandes exec/doctor/models/config/web/sessions
├── agent.py          boucle LLM → outils → LLM, approbations, détection de boucles, compaction
├── context.py        prompt système (environnement, arborescence, AGENTS.md), résumé de conversation
├── permissions.py    modes d'approbation, commandes dangereuses / sûres
├── checkpoints.py    points de restauration (/undo, /diff)
├── sessions.py       sauvegarde et reprise des conversations
├── ui.py             interface terminal (rich) et interface non interactive
├── llm/
│   ├── ollama.py         API native Ollama (streaming, outils, raisonnement, capacités du modèle)
│   ├── openai_compat.py  llama.cpp, LM Studio, vLLM… (SSE, deltas d'appels d'outils)
│   └── text_tools.py     protocole d'outils texte + parseur tolérant
├── tools/            les 18 outils (fichiers, recherche, shell, git, plan, web, docs, StackOverflow)
├── web/              client HTTP avec cache/réessais, HTML → Markdown, moteurs de recherche
└── utils/            parcours de fichiers (.gitignore), BM25, découpage de texte
```

## Tests

```bash
pip install -e ".[dev]"
pytest            # 100+ tests, sans réseau ni modèle (faux LLM scripté, transport HTTP simulé)
```

## Limites (en toute honnêteté)

- Un modèle local de 7–30 milliards de paramètres est moins fort que les meilleurs modèles propriétaires : découpez les grosses tâches, et préférez `qwen3-coder`, `devstral` ou `gpt-oss` si votre machine le permet.
- Sur CPU seul, les réponses sont lentes (quelques tokens par seconde) ; un GPU ou un Mac Apple Silicon change tout.
- Les petits modèles (≤ 3B) appellent mal les outils et peuvent tourner en rond : ils servent surtout à tester l'installation.
- DuckDuckGo peut bloquer temporairement les recherches automatisées : SearXNG règle le problème.

## Évaluation

Le dossier `evals/` contient un banc d'essai de 10 tâches (facile, moyen, difficile : bugs, refactoring, cache LRU,
versions PyPI à vérifier en ligne, CLI, Dijkstra, réseau de neurones…). Chaque tâche est jouée dans un dépôt temporaire,
puis vérifiée par des tests cachés que l'agent ne voit jamais.

```bash
python -m evals.run_eval --oracle                      # vérifie les tâches avec les solutions de référence
python -m evals.run_eval -m qwen3-coder:30b --workers 1 # évalue un modèle
python -m evals.run_eval -m qwen3:4b --ablation no-profiles,no-selfcheck   # mesure l'effet d'une fonctionnalité
```

Les résultats (JSON + tableau Markdown) sont écrits dans `evals/results/`.

## Licence

MIT — voir [LICENSE](LICENSE).
