"""
Emplacements des fichiers pour les notebooks 05 à 07.

- Petits résultats lus par les notebooks : projet/results/{extensions,online,usage}/.
- Gros fichiers (téléchargements Monash, caches volumineux) : disque E: s'il existe, sinon
  projet/_big/. Les variables d'environnement ETS_DATA_DIR et ETS_BIG_RESULTS ont priorité.
- Figures du rapport : projet/rapport/figures/.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(PROJECT, "results")
FIGURES = os.path.join(PROJECT, "rapport", "figures")

EXTENSIONS_DIR = os.path.join(RESULTS, "extensions")
ONLINE_DIR = os.path.join(RESULTS, "online")
USAGE_DIR = os.path.join(RESULTS, "usage")


def _big_root():
    return "E:/ets_projet" if os.path.isdir("E:/") else os.path.join(PROJECT, "_big")


BIG_DATA = os.environ.get("ETS_DATA_DIR", os.path.join(_big_root(), "data"))
BIG_RESULTS = os.environ.get("ETS_BIG_RESULTS", os.path.join(_big_root(), "results"))
MONASH_DIR = os.path.join(BIG_DATA, "monash")
