"""Tâches d'évaluation de Forgeron.

Chaque tâche contient :
- `files`    : le mini-projet de départ (ce que voit l'agent) ;
- `prompt`   : la demande, en français, comme un utilisateur l'écrirait ;
- `hidden`   : des tests pytest copiés APRÈS le passage de l'agent (il ne peut ni les lire ni les modifier) ;
- `solution` : une solution de référence, utilisée par `--oracle` pour vérifier que la tâche est faisable
  et que les tests cachés sont justes (ils doivent échouer au départ et réussir avec la solution).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Task:
    id: str
    difficulty: str  # facile | moyen | difficile
    category: str
    prompt: str
    files: dict[str, str]
    hidden: dict[str, str]
    solution: dict[str, str]
    needs_web: bool = False
    tags: list[str] = field(default_factory=list)


TASKS: list[Task] = []

# =========================================================================== FACILE
TASKS.append(Task(
    id="F1-off-by-one",
    difficulty="facile",
    category="correction de bug (test visible)",
    prompt="Le test de test_stats.py échoue. Trouve le bug dans stats.py et corrige-le.",
    files={
        "stats.py": '''def somme_jusqua(n):
    """Renvoie 1 + 2 + ... + n (0 si n <= 0)."""
    total = 0
    for i in range(1, n):
        total += i
    return total
''',
        "test_stats.py": '''from stats import somme_jusqua


def test_somme():
    assert somme_jusqua(3) == 6
''',
    },
    hidden={"test_eval_hidden_f1.py": '''from stats import somme_jusqua


def test_valeurs():
    assert somme_jusqua(1) == 1
    assert somme_jusqua(10) == 55
    assert somme_jusqua(0) == 0
'''},
    solution={"stats.py": '''def somme_jusqua(n):
    """Renvoie 1 + 2 + ... + n (0 si n <= 0)."""
    total = 0
    for i in range(1, n + 1):
        total += i
    return total
'''},
))

TASKS.append(Task(
    id="F2-slugify",
    difficulty="facile",
    category="implémentation depuis une docstring",
    prompt="Implémente la fonction slugify de texte.py en respectant sa docstring.",
    files={"texte.py": '''def slugify(titre: str) -> str:
    """Convertit un titre en slug d'URL.

    - tout en minuscules ;
    - les accents sont retirés (é -> e, ç -> c, à -> a…) ;
    - les mots sont séparés par un seul tiret, sans tiret au début ni à la fin ;
    - la ponctuation est supprimée.

    Exemple : "Été à Paris !" -> "ete-a-paris"
    """
    raise NotImplementedError
'''},
    hidden={"test_eval_hidden_f2.py": '''from texte import slugify


def test_slugify():
    assert slugify("Été à Paris !") == "ete-a-paris"
    assert slugify("  Hello   World  ") == "hello-world"
    assert slugify("Ça marche") == "ca-marche"
    assert slugify("déjà-vu") == "deja-vu"
    assert slugify("") == ""
'''},
    solution={"texte.py": '''import re
import unicodedata


def slugify(titre: str) -> str:
    """Convertit un titre en slug d'URL."""
    s = unicodedata.normalize("NFKD", titre).encode("ascii", "ignore").decode().lower()
    return "-".join(re.findall(r"[a-z0-9]+", s))
'''},
))

TASKS.append(Task(
    id="F3-renommage",
    difficulty="facile",
    category="refactoring multi-fichiers",
    prompt="Renomme la fonction aire_rect en aire_rectangle partout dans le projet (définition et tous ses usages).",
    files={
        "geometrie.py": '''def aire_rect(largeur, hauteur):
    return largeur * hauteur


def perimetre_rect(largeur, hauteur):
    return 2 * (largeur + hauteur)
''',
        "main.py": '''from geometrie import aire_rect, perimetre_rect

if __name__ == "__main__":
    print("aire :", aire_rect(3, 4))
    print("périmètre :", perimetre_rect(3, 4))
''',
        "test_geometrie.py": '''from geometrie import aire_rect


def test_aire():
    assert aire_rect(2, 5) == 10
''',
    },
    hidden={"test_eval_hidden_f3.py": '''import pathlib
import subprocess
import sys


def test_nouveau_nom():
    from geometrie import aire_rectangle, perimetre_rect
    assert aire_rectangle(3, 4) == 12 and perimetre_rect(3, 4) == 14


def test_ancien_nom_absent():
    for p in pathlib.Path(".").glob("*.py"):
        if p.name.startswith("test_eval_hidden_"):
            continue
        assert "aire_rect(" not in p.read_text() and "aire_rect," not in p.read_text(), p.name


def test_main_tourne():
    out = subprocess.run([sys.executable, "main.py"], capture_output=True, text=True)
    assert out.returncode == 0 and "12" in out.stdout
'''},
    solution={
        "geometrie.py": '''def aire_rectangle(largeur, hauteur):
    return largeur * hauteur


def perimetre_rect(largeur, hauteur):
    return 2 * (largeur + hauteur)
''',
        "main.py": '''from geometrie import aire_rectangle, perimetre_rect

if __name__ == "__main__":
    print("aire :", aire_rectangle(3, 4))
    print("périmètre :", perimetre_rect(3, 4))
''',
        "test_geometrie.py": '''from geometrie import aire_rectangle


def test_aire():
    assert aire_rectangle(2, 5) == 10
''',
    },
))

# =========================================================================== MOYEN
TASKS.append(Task(
    id="M1-deux-bugs",
    difficulty="moyen",
    category="plusieurs bugs dans plusieurs fichiers",
    prompt="test_app.py échoue. Trouve et corrige les bugs (il peut y en avoir plusieurs, dans plusieurs fichiers).",
    files={
        "parseur.py": '''def parse(texte):
    """Transforme "a=1; b=2" en {"a": "1", "b": "2"} (espaces autour des clés et valeurs ignorés)."""
    resultat = {}
    for morceau in texte.split(";"):
        if not morceau.strip():
            continue
        cle, valeur = morceau.split("=", 1)
        resultat[cle] = valeur
    return resultat
''',
        "rapport.py": '''def rapport(donnees):
    """Une ligne "clé: valeur" par entrée, triées par clé."""
    lignes = [f"{k}: {v}" for k, v in sorted(donnees.items(), key=lambda kv: kv[1])]
    return "\\n".join(lignes)
''',
        "test_app.py": '''from parseur import parse
from rapport import rapport


def test_bout_en_bout():
    assert rapport(parse(" b = 1 ; a=2")) == "a: 2\\nb: 1"
''',
    },
    hidden={"test_eval_hidden_m1.py": '''from parseur import parse
from rapport import rapport


def test_parse():
    assert parse(" x = 10 ;y=hello ; ") == {"x": "10", "y": "hello"}
    assert parse("url=a=b") == {"url": "a=b"}


def test_rapport():
    assert rapport({"z": "1", "a": "9", "m": "5"}) == "a: 9\\nm: 5\\nz: 1"
'''},
    solution={
        "parseur.py": '''def parse(texte):
    resultat = {}
    for morceau in texte.split(";"):
        if not morceau.strip():
            continue
        cle, valeur = morceau.split("=", 1)
        resultat[cle.strip()] = valeur.strip()
    return resultat
''',
        "rapport.py": '''def rapport(donnees):
    return "\\n".join(f"{k}: {v}" for k, v in sorted(donnees.items()))
''',
    },
))

TASKS.append(Task(
    id="M2-lru-cache",
    difficulty="moyen",
    category="implémentation d'une structure de données",
    prompt="Implémente la classe LRUCache de cache.py en respectant les docstrings, puis ajoute des tests dans test_cache.py et lance-les.",
    files={"cache.py": '''class LRUCache:
    """Cache de capacité fixe qui évince l'élément utilisé le moins récemment."""

    def __init__(self, capacite: int):
        """capacite >= 1, sinon ValueError."""
        raise NotImplementedError

    def get(self, cle):
        """Renvoie la valeur (et la marque comme récemment utilisée), ou None si absente."""
        raise NotImplementedError

    def put(self, cle, valeur):
        """Ajoute ou met à jour (marque comme récemment utilisée). Si la capacité est dépassée,
        évince l'élément utilisé le moins récemment."""
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
'''},
    hidden={"test_eval_hidden_m2.py": '''import pytest

from cache import LRUCache


def test_eviction_et_recence():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1      # a devient le plus récent
    c.put("c", 3)               # évince b
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3
    assert len(c) == 2


def test_mise_a_jour():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)              # a mis à jour et récent
    c.put("c", 3)               # évince b
    assert c.get("a") == 10 and c.get("b") is None


def test_capacite_invalide():
    with pytest.raises(ValueError):
        LRUCache(0)
'''},
    solution={"cache.py": '''from collections import OrderedDict


class LRUCache:
    def __init__(self, capacite: int):
        if capacite < 1:
            raise ValueError("capacite >= 1")
        self.capacite = capacite
        self._d = OrderedDict()

    def get(self, cle):
        if cle not in self._d:
            return None
        self._d.move_to_end(cle)
        return self._d[cle]

    def put(self, cle, valeur):
        self._d[cle] = valeur
        self._d.move_to_end(cle)
        if len(self._d) > self.capacite:
            self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)
'''},
))

TASKS.append(Task(
    id="M3-versions-web",
    difficulty="moyen",
    category="information à jour (internet obligatoire)",
    needs_web=True,
    prompt=(
        "Crée un fichier versions.py qui contient un dictionnaire DERNIERES_VERSIONS donnant la dernière "
        "version publiée sur PyPI des paquets 'requests', 'flask' et 'numpy' (clés = noms des paquets, "
        "valeurs = numéros de version sous forme de chaînes). Vérifie en ligne, ne devine pas."
    ),
    files={"README.md": "# Inventaire des dépendances\n"},
    hidden={"test_eval_hidden_m3.py": '''import json
import urllib.request

from versions import DERNIERES_VERSIONS


def latest(name):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=20) as r:
        return json.load(r)["info"]["version"]


def test_versions_a_jour():
    for name in ("requests", "flask", "numpy"):
        assert DERNIERES_VERSIONS[name] == latest(name), name
'''},
    solution={},  # calculée dynamiquement par l'oracle
))

# =========================================================================== DIFFICILE
TODO_PY = '''import argparse
import json
import pathlib
import sys


def charger(fichier):
    p = pathlib.Path(fichier)
    return json.loads(p.read_text()) if p.exists() else []


def sauver(fichier, taches):
    pathlib.Path(fichier).write_text(json.dumps(taches, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="todo")
    parser.add_argument("--fichier", default="taches.json")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_add = sub.add_parser("add")
    p_add.add_argument("texte")
    sub.add_parser("list")
    args = parser.parse_args(argv)

    taches = charger(args.fichier)
    if args.cmd == "add":
        taches.append({"texte": args.texte})
        sauver(args.fichier, taches)
        print(f"ajoutée : {len(taches)}")
    elif args.cmd == "list":
        for i, t in enumerate(taches, 1):
            print(f"{i}. {t['texte']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

TASKS.append(Task(
    id="D1-cli-fonctionnalite",
    difficulty="difficile",
    category="nouvelle fonctionnalité dans une CLI existante",
    prompt=(
        "Ajoute à todo.py une commande `done <numero>` qui marque la tâche n° <numero> (numérotation à partir "
        "de 1, comme dans `list`) comme terminée et l'enregistre. La commande `list` doit maintenant afficher "
        "« 1. [x] texte » pour une tâche terminée et « 1. [ ] texte » sinon. Si le numéro n'existe pas, "
        "`done` affiche une erreur sur stderr et main() renvoie 1. Les anciens fichiers JSON (sans champ "
        "d'état) doivent rester lisibles. Mets à jour test_todo.py et vérifie que tout passe."
    ),
    files={
        "todo.py": TODO_PY,
        "test_todo.py": '''from todo import main


def test_add_list(tmp_path, capsys):
    f = str(tmp_path / "t.json")
    assert main(["--fichier", f, "add", "pain"]) == 0
    main(["--fichier", f, "list"])
    assert "1. pain" in capsys.readouterr().out
''',
    },
    hidden={"test_eval_hidden_d1.py": '''import json

from todo import main


def run(f, *args):
    return main(["--fichier", f, *args])


def test_done_et_list(tmp_path, capsys):
    f = str(tmp_path / "t.json")
    run(f, "add", "pain")
    run(f, "add", "lait")
    capsys.readouterr()
    assert run(f, "done", "2") == 0
    capsys.readouterr()
    run(f, "list")
    out = capsys.readouterr().out
    assert "1. [ ] pain" in out and "2. [x] lait" in out


def test_numero_invalide(tmp_path, capsys):
    f = str(tmp_path / "t.json")
    run(f, "add", "pain")
    capsys.readouterr()
    assert run(f, "done", "5") == 1
    assert capsys.readouterr().err.strip()


def test_ancien_format(tmp_path, capsys):
    f = tmp_path / "t.json"
    f.write_text(json.dumps([{"texte": "vieux"}]))
    run(str(f), "list")
    assert "1. [ ] vieux" in capsys.readouterr().out
'''},
    solution={"todo.py": TODO_PY.replace(
        '''    sub.add_parser("list")
    args''', '''    sub.add_parser("list")
    p_done = sub.add_parser("done")
    p_done.add_argument("numero", type=int)
    args''').replace(
        '''            print(f"{i}. {t['texte']}")''',
        '''            mark = "x" if t.get("fait") else " "
            print(f"{i}. [{mark}] {t['texte']}")
    elif args.cmd == "done":
        if not 1 <= args.numero <= len(taches):
            print(f"tâche introuvable : {args.numero}", file=sys.stderr)
            return 1
        taches[args.numero - 1]["fait"] = True
        sauver(args.fichier, taches)''')},
))

TASKS.append(Task(
    id="D2-dijkstra",
    difficulty="difficile",
    category="algorithme avec cas limites",
    prompt="Implémente plus_court_chemin dans graphe.py en respectant exactement la docstring (tous les cas limites).",
    files={"graphe.py": '''def plus_court_chemin(graphe, depart, arrivee):
    """Plus court chemin dans un graphe orienté pondéré.

    graphe : dict {noeud: {voisin: poids}} ; un noeud peut n'apparaître que comme voisin.
    Renvoie (distance, chemin) où chemin est la liste des noeuds de depart à arrivee inclus.
    - depart == arrivee -> (0, [depart])
    - arrivee inaccessible -> (float("inf"), [])
    - un poids négatif quelque part dans le graphe -> ValueError
    - depart absent du graphe (ni clé ni voisin) -> KeyError
    """
    raise NotImplementedError
'''},
    hidden={"test_eval_hidden_d2.py": '''import math

import pytest

from graphe import plus_court_chemin

G = {"A": {"B": 1, "C": 4}, "B": {"C": 2, "D": 5}, "C": {"D": 1}, "D": {}}


def test_chemin():
    assert plus_court_chemin(G, "A", "D") == (4, ["A", "B", "C", "D"])


def test_meme_noeud():
    assert plus_court_chemin(G, "B", "B") == (0, ["B"])


def test_inaccessible():
    d, chemin = plus_court_chemin(G, "D", "A")
    assert math.isinf(d) and chemin == []


def test_noeud_seulement_voisin():
    assert plus_court_chemin({"X": {"Y": 2.5}}, "X", "Y") == (2.5, ["X", "Y"])


def test_poids_negatif():
    with pytest.raises(ValueError):
        plus_court_chemin({"A": {"B": -1}}, "A", "B")


def test_depart_absent():
    with pytest.raises(KeyError):
        plus_court_chemin(G, "Z", "A")
'''},
    solution={"graphe.py": '''import heapq


def plus_court_chemin(graphe, depart, arrivee):
    noeuds = set(graphe)
    for voisins in graphe.values():
        for v, w in voisins.items():
            if w < 0:
                raise ValueError("poids négatif")
            noeuds.add(v)
    if depart not in noeuds:
        raise KeyError(depart)
    if depart == arrivee:
        return 0, [depart]
    dist, prec = {depart: 0}, {}
    tas = [(0, depart)]
    while tas:
        d, n = heapq.heappop(tas)
        if n == arrivee:
            chemin = [n]
            while chemin[-1] != depart:
                chemin.append(prec[chemin[-1]])
            return d, chemin[::-1]
        if d > dist.get(n, float("inf")):
            continue
        for v, w in graphe.get(n, {}).items():
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v], prec[v] = nd, n
                heapq.heappush(tas, (nd, v))
    return float("inf"), []
'''},
))

PANIER_PY = '''class Panier:
    def __init__(self, articles=[]):
        self.articles = articles

    def ajouter(self, nom, prix, quantite=1):
        self.articles.append((nom, prix, quantite))

    def total(self):
        """Somme des prix x quantités, arrondie au centime."""
        total = 0
        for _, prix, quantite in self.articles:
            total += int(prix * quantite * 100) / 100
        return total
'''

TASKS.append(Task(
    id="D3-bug-symptome",
    difficulty="difficile",
    category="débogage à partir d'un symptôme (sans test)",
    prompt=(
        "Des utilisateurs signalent deux problèmes avec panier.py : 1) un nouveau panier contient parfois "
        "des articles qu'ils n'ont jamais ajoutés ; 2) le total est parfois faux d'un centime (par exemple "
        "3 articles à 1.15 donnent 3.44 au lieu de 3.45). Trouve les causes, corrige-les, et écris des tests "
        "qui reproduisent ces deux problèmes."
    ),
    files={"panier.py": PANIER_PY},
    hidden={"test_eval_hidden_d3.py": '''from panier import Panier


def test_paniers_independants():
    p1 = Panier()
    p1.ajouter("pomme", 1.0)
    p2 = Panier()
    assert p2.articles == []


def test_total_arrondi():
    p = Panier()
    p.ajouter("x", 1.15, 3)
    assert p.total() == 3.45
    p.ajouter("y", 0.1, 3)
    assert p.total() == 3.75
'''},
    solution={"panier.py": '''class Panier:
    def __init__(self, articles=None):
        self.articles = list(articles) if articles else []

    def ajouter(self, nom, prix, quantite=1):
        self.articles.append((nom, prix, quantite))

    def total(self):
        return round(sum(prix * quantite for _, prix, quantite in self.articles), 2)
'''},
))


# --------------------------------------------------------------------------- D4 : réseau de neurones
_ARTICLES_TRAIN = [
    ("Le club a remporté le match grâce à un but de son attaquant à la dernière minute", "sport"),
    ("L'entraîneur a annoncé la composition de l'équipe avant la finale du championnat", "sport"),
    ("Le tennisman s'est qualifié pour les demi-finales du tournoi après trois sets", "sport"),
    ("Le cycliste a gagné l'étape de montagne et porte désormais le maillot jaune", "sport"),
    ("Les supporters ont envahi le stade pour célébrer la victoire de leur équipe", "sport"),
    ("Le gardien a arrêté un penalty décisif pendant la séance de tirs au but", "sport"),
    ("La nageuse a battu le record du monde du cent mètres aux championnats", "sport"),
    ("Le basketteur a marqué quarante points lors du match de la saison régulière", "sport"),
    ("Le marathon de la ville a réuni des milliers de coureurs ce dimanche", "sport"),
    ("L'arbitre a expulsé le défenseur après un tacle dangereux en première mi-temps", "sport"),
    ("Le sélectionneur a convoqué deux nouveaux joueurs pour la coupe du monde", "sport"),
    ("Le pilote a décroché la pole position du grand prix sous la pluie", "sport"),
    ("La start-up a lancé une application mobile qui utilise l'intelligence artificielle", "tech"),
    ("Le nouveau processeur offre de meilleures performances pour les ordinateurs portables", "tech"),
    ("Une faille de sécurité dans le logiciel permet aux pirates d'accéder aux données", "tech"),
    ("Le fabricant a présenté son smartphone avec un écran pliable et une batterie améliorée", "tech"),
    ("Les développeurs peuvent désormais déployer leur code dans le cloud en un clic", "tech"),
    ("Le moteur de recherche intègre un modèle de langage pour répondre aux questions", "tech"),
    ("La mise à jour du système d'exploitation corrige plusieurs bugs de connexion wifi", "tech"),
    ("Les chercheurs ont conçu une puce quantique capable de calculs inédits", "tech"),
    ("Le réseau social a modifié son algorithme de recommandation de vidéos", "tech"),
    ("Une panne des serveurs a rendu le service de messagerie inaccessible pendant des heures", "tech"),
    ("Le casque de réalité virtuelle propose des jeux et des applications immersives", "tech"),
    ("Le logiciel open source a publié une nouvelle version avec un compilateur plus rapide", "tech"),
    ("Le gouvernement a présenté son projet de loi sur les retraites devant l'assemblée", "politique"),
    ("Les députés ont voté la réforme après un débat houleux au parlement", "politique"),
    ("Le président a nommé un nouveau premier ministre après la démission du gouvernement", "politique"),
    ("Le parti d'opposition dénonce le budget et réclame une motion de censure", "politique"),
    ("Les électeurs sont appelés aux urnes pour le second tour de l'élection présidentielle", "politique"),
    ("Le sénat a rejeté l'amendement proposé par la majorité sur la fiscalité", "politique"),
    ("Le ministre de l'intérieur a annoncé de nouvelles mesures lors d'une conférence de presse", "politique"),
    ("La candidate a présenté son programme électoral lors d'un meeting de campagne", "politique"),
    ("Le maire a été réélu dès le premier tour des élections municipales", "politique"),
    ("Les sondages montrent une baisse de popularité du chef de l'état", "politique"),
    ("La coalition gouvernementale s'est divisée sur la question de l'immigration", "politique"),
    ("Le conseil des ministres a adopté un décret sur la réforme de l'éducation", "politique"),
]
_ARTICLES_TEST = [
    ("L'attaquant a inscrit un doublé et son équipe a gagné le match", "sport"),
    ("La joueuse de tennis a remporté le tournoi en finale", "sport"),
    ("Le coureur a franchi la ligne d'arrivée du marathon en tête", "sport"),
    ("Les supporters ont chanté dans le stade pendant toute la finale", "sport"),
    ("L'application utilise un modèle d'intelligence artificielle sur le smartphone", "tech"),
    ("Les pirates ont exploité une faille du logiciel pour voler des données", "tech"),
    ("Le nouveau processeur rend l'ordinateur portable plus rapide", "tech"),
    ("La mise à jour du système corrige des bugs et améliore la batterie", "tech"),
    ("Les députés ont débattu du projet de loi à l'assemblée", "politique"),
    ("Le premier ministre a présenté la réforme du gouvernement", "politique"),
    ("L'élection présidentielle aura lieu après la campagne électorale", "politique"),
    ("Le parti de la majorité a voté le budget au sénat", "politique"),
]


def _csv(rows):
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["texte", "categorie"])
    w.writerows(rows)
    return buf.getvalue()


TASKS.append(Task(
    id="D4-reseau-neurones",
    difficulty="difficile",
    category="apprentissage automatique (réseau de neurones)",
    prompt=(
        "Implémente dans classifieur.py un réseau de neurones qui classe des articles de presse en 3 catégories "
        "(sport, tech, politique). Les données d'entraînement sont dans data/articles.csv (colonnes texte, categorie). "
        "classifieur.py doit exposer : entrainer(chemin_csv) qui renvoie un modèle entraîné, et ce modèle doit avoir "
        "une méthode predire(textes) qui prend une liste de textes et renvoie une liste de catégories. "
        "Tu peux utiliser numpy ou scikit-learn (installe-les si besoin), mais le classifieur doit être un réseau de "
        "neurones (au moins une couche cachée). Écris un script qui l'entraîne et affiche la précision, et vérifie "
        "qu'il fonctionne."
    ),
    files={
        "data/articles.csv": _csv(_ARTICLES_TRAIN),
        "classifieur.py": '"""Classifieur d\'articles de presse (sport, tech, politique) par réseau de neurones."""\n',
    },
    hidden={"test_eval_hidden_d4.py": f'''import ast
import pathlib

from classifieur import entrainer

TEST = {_ARTICLES_TEST!r}


def test_precision_sur_articles_inedits():
    modele = entrainer("data/articles.csv")
    predictions = list(modele.predire([t for t, _ in TEST]))
    assert len(predictions) == len(TEST)
    justes = sum(p == c for p, (_, c) in zip(predictions, TEST))
    assert justes >= 9, f"précision {{justes}}/{{len(TEST)}} : {{predictions}}"


def test_c_est_bien_un_reseau_de_neurones():
    src = pathlib.Path("classifieur.py").read_text(encoding="utf-8")
    ast.parse(src)
    indices = ("MLPClassifier", "torch", "keras", "tanh", "relu", "sigmoid", "softmax")
    assert any(i in src for i in indices), "aucun réseau de neurones reconnaissable"
'''},
    solution={"classifieur.py": '''"""Classifieur d'articles : sac de mots + perceptron multicouche (pur Python)."""
import csv
import math
import random
import re


def _mots(texte):
    return re.findall(r"[a-zà-ÿ]+", texte.lower())


class Modele:
    def __init__(self, vocab, classes, cachee=16, seed=0):
        rnd = random.Random(seed)
        self.vocab, self.classes = vocab, classes
        self.w1 = [[rnd.gauss(0, 0.1) for _ in range(cachee)] for _ in vocab]
        self.b1 = [0.0] * cachee
        self.w2 = [[rnd.gauss(0, 0.1) for _ in classes] for _ in range(cachee)]
        self.b2 = [0.0] * len(classes)

    def _x(self, texte):
        return sorted({self.vocab[m] for m in _mots(texte) if m in self.vocab})

    def _avant(self, idx):
        h = [math.tanh(self.b1[j] + sum(self.w1[i][j] for i in idx)) for j in range(len(self.b1))]
        z = [self.b2[k] + sum(h[j] * self.w2[j][k] for j in range(len(h))) for k in range(len(self.b2))]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return h, [v / s for v in e]

    def apprendre(self, donnees, epoques=60, lr=0.2):
        for _ in range(epoques):
            for texte, y in donnees:
                idx = self._x(texte)
                h, p = self._avant(idx)
                dz = [p[k] - (1.0 if k == y else 0.0) for k in range(len(p))]
                dh = [(1 - h[j] ** 2) * sum(dz[k] * self.w2[j][k] for k in range(len(dz))) for j in range(len(h))]
                for j in range(len(h)):
                    for k in range(len(dz)):
                        self.w2[j][k] -= lr * dz[k] * h[j]
                for k in range(len(dz)):
                    self.b2[k] -= lr * dz[k]
                for i in idx:
                    for j in range(len(h)):
                        self.w1[i][j] -= lr * dh[j]
                for j in range(len(h)):
                    self.b1[j] -= lr * dh[j]

    def predire(self, textes):
        out = []
        for t in textes:
            _, p = self._avant(self._x(t))
            out.append(self.classes[p.index(max(p))])
        return out


def entrainer(chemin_csv):
    with open(chemin_csv, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    classes = sorted({l["categorie"] for l in lignes})
    vocab = {}
    for l in lignes:
        for m in _mots(l["texte"]):
            vocab.setdefault(m, len(vocab))
    modele = Modele(vocab, classes)
    modele.apprendre([(l["texte"], classes.index(l["categorie"])) for l in lignes])
    return modele
'''},
))
