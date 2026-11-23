"""
Chargement des 3003 séries de la compétition M3 (Makridakis & Hibon, 2000).

Source : Monash Time Series Forecasting Repository (Godahewa et al., 2021), Zenodo
    m3_yearly_dataset.tsf     (645 séries, h = 6)   record 4656222
    m3_quarterly_dataset.tsf  (756 séries, h = 8)   record 4656262
    m3_monthly_dataset.tsf    (1428 séries, h = 18) record 4656298
    m3_other_dataset.tsf      (174 séries, h = 8)   record 4656335
Les fichiers contiennent les séries COMPLÈTES (apprentissage + test) ; la partie test
est faite des h dernières valeurs, comme dans la compétition. Ordre identique au
fichier officiel M3C.xls : N1..N645 annuelles, N646..N1401 trimestrielles,
N1402..N2829 mensuelles, N2830..N3003 autres.

Si les fichiers manquent, download_m3() les télécharge (Colab : à lancer une fois).
"""
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

DEFAULT_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "m3"))

CATEGORIES = {
    #  nom          fichier                     m   h   enregistrement Zenodo, premier N
    "yearly":    ("m3_yearly_dataset.tsf",      1,  6,  4656222, 1),
    "quarterly": ("m3_quarterly_dataset.tsf",   4,  8,  4656262, 646),
    "monthly":   ("m3_monthly_dataset.tsf",    12, 18,  4656298, 1402),
    "other":     ("m3_other_dataset.tsf",       1,  8,  4656335, 2830),
}


@dataclass
class Series:
    id: str            # identifiant officiel M3, ex. "N1402"
    category: str      # yearly / quarterly / monthly / other
    m: int             # période saisonnière
    h: int             # horizon de prévision imposé par M3
    y_train: np.ndarray
    y_test: np.ndarray

    @property
    def n(self):
        return len(self.y_train)


def download_m3(data_dir: str = DEFAULT_DIR):
    os.makedirs(data_dir, exist_ok=True)
    for cat, (fname, _, _, rec, _) in CATEGORIES.items():
        path = os.path.join(data_dir, fname)
        if os.path.exists(path):
            continue
        url = f"https://zenodo.org/api/records/{rec}/files/{fname.replace('.tsf', '')}.zip/content"
        with urllib.request.urlopen(url) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(data_dir)
    return data_dir


def _read_tsf(path):
    out = []
    in_data = False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if not in_data:
                continue
            values = line.split(":")[-1]
            out.append(np.array([float(v) for v in values.split(",")]))
    return out


def load_m3(categories=None, data_dir: str = DEFAULT_DIR, download: bool = True):
    """Liste de Series (toutes les catégories par défaut, dans l'ordre officiel N1..N3003)."""
    categories = categories or list(CATEGORIES)
    if download:
        download_m3(data_dir)
    series = []
    for cat in categories:
        fname, m, h, _, first = CATEGORIES[cat]
        for i, y in enumerate(_read_tsf(os.path.join(data_dir, fname))):
            series.append(Series(f"N{first + i}", cat, m, h, y[:-h].copy(), y[-h:].copy()))
    return series
