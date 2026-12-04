"""
Jeux de données hors M3 utilisés par le notebook 04 (limites et comparaisons).

Tous les fichiers sont dans data/ (petits, < 250 Ko chacun) :

    data/health/hospital/hospital_dataset.tsf
        767 séries MENSUELLES de nombres de patients (produits médicaux), 2000-2006,
        84 points, package R expsmooth (Hyndman). Monash, Zenodo 4656014. Petits comptages
        (aucun zéro dans les séries gardées). Horizon h = 12 (convention Monash).
    data/health/covid_deaths/covid_deaths_dataset.tsf
        266 séries QUOTIDIENNES de décès COVID-19 CUMULÉS (pays / États), 22/01 -> 20/08/2020,
        212 points, Johns Hopkins. Monash, Zenodo 4656009. Beaucoup de zéros au début,
        tendances fortes. Horizon h = 30 (convention Monash), m = 7.
    data/health/eeg/eeg.txt
        un segment EEG de 4097 points (format des enregistrements de Bonn, ~173,6 Hz),
        fourni avec NeuroKit2. Valeurs NÉGATIVES et oscillations : hors du domaine des
        modèles multiplicatifs et des tendances ETS. On le découpe en fenêtres.
    data/health/r_datasets/r_datasets.csv
        ldeaths (décès mensuels par maladies pulmonaires, Royaume-Uni, 1974-1979),
        USAccDeaths (décès accidentels mensuels, USA, 1973-1978), AirPassengers (témoin
        classique de saisonnalité multiplicative). Exportés de R (package datasets).
    ../projet approfondissement 2/nyc_taxi.csv  (TP2 de l'UE)
        passagers de taxi à New York, pas de 30 min, 01/07/2014 -> 31/01/2015.
        Agrégé au JOUR (m = 7) ; variables calendaires pour l'ARIMAX.

Chaque fonction renvoie une liste de m3data.Series (id, category, m, h, y_train, y_test).
"""
import os

import numpy as np
import pandas as pd

from .m3data import Series

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data"))
HEALTH = os.path.join(DATA, "health")
UE_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "..", "projet approfondissement 2"))


def read_tsf(path):
    """Lecteur minimal du format .tsf de Monash : renvoie [(nom, valeurs)]."""
    out, in_data = [], False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if in_data:
                parts = line.split(":")
                vals = np.array([np.nan if v == "?" else float(v) for v in parts[-1].split(",")])
                out.append((parts[0], vals))
    return out


def _split(name, cat, y, m, h):
    y = np.asarray(y, float)
    return Series(id=name, category=cat, m=m, h=h, y_train=y[:-h], y_test=y[-h:])


def load_hospital(h=12):
    rows = read_tsf(os.path.join(HEALTH, "hospital", "hospital_dataset.tsf"))
    return [_split(f"H{name}", "hospital", y, 12, h) for name, y in rows]


def load_covid(h=30, min_total=10):
    """Décès cumulés ; on écarte les séries quasi nulles (moins de min_total décès au total)."""
    rows = read_tsf(os.path.join(HEALTH, "covid_deaths", "covid_deaths_dataset.tsf"))
    return [_split(f"C{name}", "covid", y, 7, h) for name, y in rows if np.nanmax(y) >= min_total]


def load_eeg(window=272, h=16, n_windows=15):
    """Fenêtres disjointes de `window` points : apprentissage window - h, test h. m = 1."""
    y = np.loadtxt(os.path.join(HEALTH, "eeg", "eeg.txt"))
    out = []
    for k in range(min(n_windows, len(y) // window)):
        seg = y[k * window:(k + 1) * window]
        out.append(_split(f"EEG{k:02d}", "eeg", seg, 1, h))
    return out


def load_r_series(h=12):
    d = pd.read_csv(os.path.join(HEALTH, "r_datasets", "r_datasets.csv"))
    return [_split(name, "r_classic", g["value"].to_numpy(float), 12, h)
            for name, g in d.groupby("series", sort=False)]


# --------------------------------------------------------------------- NYC taxi (TP2)
# Jours atypiques connus à l'avance (variables exogènes de l'ARIMAX). Le blizzard des
# 26-27/01/2015 avait été annoncé plusieurs jours avant (interdiction de circuler).
NYC_EVENTS = {
    "2014-07-04": "fête nationale", "2014-09-01": "Labor Day", "2014-11-02": "marathon",
    "2014-11-27": "Thanksgiving", "2014-12-25": "Noël", "2015-01-01": "Nouvel an",
    "2015-01-26": "blizzard", "2015-01-27": "blizzard",
}


def load_nyc_taxi_daily(h=28):
    """Série journalière (somme des pas de 30 min) + variable exogène « jour atypique » (0/1)."""
    path = os.path.join(UE_DIR, "nyc_taxi.csv")
    d = pd.read_csv(path, parse_dates=["timestamp"])
    daily = d.set_index("timestamp")["value"].resample("D").sum()
    daily = daily[daily.index < "2015-02-01"]
    # Une seule variable « jour atypique connu à l'avance » : son effet est appris sur les
    # jours fériés / marathon de l'apprentissage, puis appliqué au blizzard (annoncé) du test.
    X = pd.DataFrame(0.0, index=daily.index, columns=["jour atypique"])
    for day in NYC_EVENTS:
        if pd.Timestamp(day) in X.index:
            X.loc[pd.Timestamp(day), "jour atypique"] = 1.0
    s = _split("nyc_taxi", "nyc_taxi", daily.to_numpy(float), 7, h)
    return s, daily, X


def load_nyc_taxi_30min():
    """Série au pas de 30 min (48 pas par jour), jusqu'au 31/01/2015 inclus : (valeurs, index)."""
    path = os.path.join(UE_DIR, "nyc_taxi.csv")
    d = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")["value"]
    d = d[d.index < "2015-02-01"]
    return d.to_numpy(float), d.index


# --------------------------------------------------------------------- Monash (notebook 05)
# Jeux téléchargés depuis Zenodo vers paths.MONASH_DIR (disque E:). (nom, record Zenodo,
# période saisonnière utilisée par l'ETS, horizon). Hebdomadaire : ETS NON saisonnier
# (m = 52 dépasse la limite pratique de l'ETS, comme dans forecast::ets, limitée à m <= 24).
MONASH = {
    "tourism_monthly": (4656096, 12, 24),
    "tourism_quarterly": (4656093, 4, 8),
    "nn5_weekly": (4656125, 1, 8),
    "traffic_weekly": (4656135, 1, 8),
}
# Période de l'échelle du MASE (Godahewa et al. 2021 : naïf saisonnier à la fréquence du jeu).
MONASH_MASE_M = {"tourism_monthly": 12, "tourism_quarterly": 4, "nn5_weekly": 52, "traffic_weekly": 52}


def load_monash(name, download=True):
    """Liste de Series d'un jeu Monash (apprentissage = tout sauf les h derniers points)."""
    import io
    import urllib.request
    import zipfile
    from .paths import MONASH_DIR
    rec, m, h = MONASH[name]
    path = os.path.join(MONASH_DIR, f"{name}_dataset.tsf")
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        os.makedirs(MONASH_DIR, exist_ok=True)
        url = f"https://zenodo.org/api/records/{rec}/files/{name}_dataset.zip/content"
        with urllib.request.urlopen(url, timeout=120) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(MONASH_DIR)
    return [_split(f"{name}:{sid}", name, y, m, h) for sid, y in read_tsf(path)]


def load_health_all(sample=None, seed=0):
    """Tous les jeux de santé + R, avec éventuellement `sample` séries tirées par jeu."""
    rng = np.random.default_rng(seed)
    out = []
    for group in (load_hospital(), load_covid(), load_eeg(), load_r_series()):
        if sample and len(group) > sample:
            idx = np.sort(rng.choice(len(group), size=sample, replace=False))
            group = [group[i] for i in idx]
        out += group
    return out


def describe(series):
    """Petit tableau descriptif : effectifs, longueurs, présence de zéros / valeurs négatives."""
    rows = {}
    for cat in dict.fromkeys(s.category for s in series):
        g = [s for s in series if s.category == cat]
        yy = [np.concatenate([s.y_train, s.y_test]) for s in g]
        rows[cat] = {"séries": len(g), "m": g[0].m, "h": g[0].h,
                     "n apprentissage": int(np.median([s.n for s in g])),
                     "% séries avec un zéro": 100 * np.mean([np.any(y == 0) for y in yy]),
                     "% séries avec y < 0": 100 * np.mean([np.any(y < 0) for y in yy]),
                     "% séries admettant les modèles M": 100 * np.mean([np.all(s.y_train > 0) for s in g])}
    return pd.DataFrame(rows).T
