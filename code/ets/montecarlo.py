"""
Étude Monte Carlo de la sélection de modèle : section 7 du papier (tableaux 16 et 17).

Protocole du papier : pour chacun des 8 modèles non saisonniers du tableau 17, simuler
5000 séries, appliquer l'algorithme automatique (section 4.2) et compter :
    - le modèle exact retrouvé,
    - le bon type d'erreur (A / M),
    - la bonne tendance (N / A / M / D).

Ce que le papier NE précise PAS (à fixer et à dire dans le rapport) :
    - la longueur n des séries simulées -> paramètre n (on étudie sa sensibilité) ;
    - le critère d'estimation -> par défaut celui retenu en section 5 (AMSE, init full) ;
    - la règle d'admissibilité face aux valeurs négatives -> 'paper' (littérale) par défaut,
      car ETS(A,M,N) du tableau 17 (l0 = 0.1, sigma = 0.15) produit presque toujours des
      valeurs négatives ; avec la règle 'strict', le vrai modèle serait exclu.
"""
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from .auto import auto_ets
from .paper_tables import TABLE17
from .recursions import ETSParams, ETSState, simulate
from .spec import parse_spec
from .experiments import parallel_map, wait_for_memory

MODELS = list(TABLE17)


def true_model(name):
    a, b, phi, sigma, l0, b0 = TABLE17[name]
    spec = parse_spec(name)
    params = ETSParams(alpha=a, beta=b or 0.0, phi=phi or 1.0)
    return spec, params, ETSState(l0, b0 or 0.0), sigma


def simulate_series(name, n, rng):
    spec, params, x0, sigma = true_model(name)
    return simulate(spec, params, x0, n, sigma=sigma, rng=rng)


def run_one(name, n, seed, method="amse", init="full", admissibility="paper"):
    rng = np.random.default_rng(seed)
    y = simulate_series(name, n, rng)
    row = {"true": name, "n": n, "seed": seed, "positive": bool(np.all(y > 0)),
           "has_zero": bool(np.any(y == 0))}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = auto_ets(y, m=1, method=method, init=init, admissibility=admissibility)
        names = [f.spec.name for f in res.fits]
        row["candidates"] = len(names)
        row["true_candidate"] = name in names
        row["aic"] = min(res.fits, key=lambda f: f.aic).spec.name
        row["bic"] = min(res.fits, key=lambda f: f.bic).spec.name
        # AICc (Hurvich & Tsai) : piste d'extension, k = nb de paramètres de theta (convention du papier)
        row["aicc"] = min(res.fits, key=lambda f: f.aic + 2 * f.spec.n_params * (f.spec.n_params + 1)
                          / max(n - f.spec.n_params - 1, 1)).spec.name
        # même AIC mais en comptant aussi les états initiaux dans p (autre convention)
        row["aic_states"] = min(res.fits, key=lambda f: f.lstar + 2 * (f.spec.n_params
                                                                         + f.spec.n_free_states)).spec.name
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def run_mc(models=MODELS, n=100, n_series=5000, method="amse", init="full",
           admissibility="paper", out_path=None, n_jobs=1, seed=2002, chunk=200, verbose=True):
    """Lance la simulation (reprise possible, n_jobs=1 par défaut). Graines : seed + indice de série."""
    rows = []
    if out_path and os.path.exists(out_path):
        with open(out_path, "rb") as fh:
            rows = pickle.load(fh)
    done = {(r["true"], r["seed"]) for r in rows}
    tasks = [(name, seed + i) for name in models for i in range(n_series)
             if (name, seed + i) not in done]
    if verbose:
        print(f"n={n} {method}/{init}/{admissibility} : {len(done)} faites, {len(tasks)} à faire, n_jobs={n_jobs}")
    t0 = time.perf_counter()
    with parallel_map(n_jobs) as run:
        for i in range(0, len(tasks), chunk):
            wait_for_memory(verbose=verbose)
            batch = tasks[i:i + chunk]
            rows += run(run_one, [(name, n, s, method, init, admissibility) for name, s in batch])
            if out_path:
                os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                with open(out_path + ".tmp", "wb") as fh:
                    pickle.dump(rows, fh)
                os.replace(out_path + ".tmp", out_path)
            if verbose:
                k = i + len(batch)
                el = time.perf_counter() - t0
                print(f"  {k}/{len(tasks)}  {el / 60:.1f} min, reste ~{el / k * (len(tasks) - k) / 60:.1f} min",
                      flush=True)
    return pd.DataFrame(rows)


def table16(df, criterion="aic"):
    """Pourcentages du tableau 16 pour un critère de sélection ('aic', 'bic', 'aicc', 'aic_states')."""
    d = df[df.get("error").isna()] if "error" in df else df
    out = {}
    for name in MODELS:
        g = d[d["true"] == name]
        if not len(g):
            continue
        sel = g[criterion]
        out[name] = {
            "modèle correct": 100 * np.mean(sel == name),
            "erreur correcte (A/M)": 100 * np.mean(sel.str[4] == name[4]),
            "tendance correcte": 100 * np.mean(sel.str[6] == name[6]),
        }
    return pd.DataFrame(out)


def trend_confusion(df, criterion="aic"):
    """Matrice de confusion vraie tendance x tendance retenue (en %)."""
    d = df.dropna(subset=[criterion]).copy()
    d["vraie tendance"] = d["true"].str[6]
    d["tendance retenue"] = d[criterion].str[6]
    tab = pd.crosstab(d["vraie tendance"], d["tendance retenue"], normalize="index") * 100
    return tab.reindex(index=["N", "A", "M", "D"], columns=["N", "A", "M", "D"]).fillna(0.0)
