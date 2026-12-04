"""
Analyse des limites de l'algorithme ETS du papier et comparaison avec d'autres méthodes
(notebook 04). Tout calcul lourd passe par run_cached : résultats sauvegardés dans
results/limits/<partie>.pkl, reprise possible après interruption, 1 processus par défaut,
pause automatique si la mémoire libre devient trop faible (experiments.wait_for_memory).

Parties (même découpage que le notebook et que scripts/run_limits.py) :
    residuals   famille 1 : diagnostic des résidus sur M3 (normalité, blancheur, ARCH)
    synthetic   familles 1 et 2 : hypothèses violées (Student, AR(1), saut de variance),
                données hors classe ETS (AR(2), ARMA, régimes de Markov) et stress test
                (valeur aberrante, saut de niveau, rupture de tendance)
    compare     famille 2 : ETS contre les méthodes du cours sur M3 et sur les données de santé
    nyc         famille 2 : ETS / SARIMA / ARIMAX (variables calendaires) sur NYC taxi (TP2)
    positivity  hypothèse de positivité : exclusion, translation, normalisation, log, ε tronqué
    holdout     famille 3 : sélection par validation (holdout) contre AIC
    bounds      famille 3 : bornes [0.1, 0.9] relâchées dans le Monte Carlo du papier
    multistart  famille 3 : optima locaux (plusieurs points de départ)
    bootstrap   famille 4 : intervalles avec réestimation des paramètres (incertitude de θ)
Les analyses « sans calcul » (poids d'Akaike, combinaison, effet de n, divergence des
tendances, sMAPE contre MASE, couverture par horizon) lisent results/m3_amse_full.pkl.
"""
import contextlib
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from .experiments import parallel_map, wait_for_memory

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "..", "results"))
LIMITS_DIR = os.path.join(RESULTS, "limits")
M3_PKL = os.path.join(RESULTS, "m3_amse_full.pkl")


# =============================================================================
# Exécuteur commun (sauvegarde régulière, reprise, garde-fou mémoire)
# =============================================================================
def _path(name, base_dir=None):
    return os.path.join(base_dir or LIMITS_DIR, f"{name}.pkl")


def load_part(name, base_dir=None):
    p = _path(name, base_dir)
    if not os.path.exists(p):
        return {}
    with open(p, "rb") as fh:
        return pickle.load(fh)


def _save(done, name, base_dir=None):
    os.makedirs(base_dir or LIMITS_DIR, exist_ok=True)
    tmp = _path(name, base_dir) + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(done, fh)
    os.replace(tmp, _path(name, base_dir))


def _safe(func, key, *args):
    t0 = time.perf_counter()
    try:
        out = func(*args)
    except Exception as exc:                      # une tâche qui échoue n'arrête pas le calcul
        out = {"error": repr(exc)}
    out["key"] = key
    out["time"] = time.perf_counter() - t0
    return out


def run_cached(name, tasks, func, n_jobs=1, chunk=20, verbose=True, base_dir=None):
    """
    tasks : liste de (clé unique, tuple d'arguments de func). Les clés déjà calculées
    sont sautées. Renvoie le dictionnaire clé -> résultat (dict).
    base_dir : dossier du cache (défaut : results/limits ; les notebooks 05-07 utilisent
    results/extensions, results/online, results/usage).
    """
    done = load_part(name, base_dir)
    todo = [(k, a) for k, a in tasks if k not in done]
    if verbose:
        print(f"[{name}] {len(done)} faites, {len(todo)} à faire (n_jobs={n_jobs})", flush=True)
    t0 = time.perf_counter()
    with parallel_map(n_jobs) as run:
        for i in range(0, len(todo), chunk):
            wait_for_memory(verbose=verbose)
            batch = todo[i:i + chunk]
            for r in run(_safe, [(func, k) + tuple(a) for k, a in batch]):
                done[r["key"]] = r
            _save(done, name, base_dir)
            if verbose:
                k = i + len(batch)
                el = time.perf_counter() - t0
                print(f"  [{name}] {k}/{len(todo)}  {el / 60:.1f} min, reste ~{el / k * (len(todo) - k) / 60:.1f} min",
                      flush=True)
    return done


def as_frame(done):
    return pd.DataFrame([r for r in done.values() if "error" not in r])


def n_errors(done):
    return sum("error" in r for r in done.values())


# =============================================================================
# Métriques (famille 4)
# =============================================================================
def mase_scale(y_train, m):
    """Échelle du MASE (Hyndman & Koehler, 2006) : MAE in-sample de la prévision naïve saisonnière."""
    y = np.asarray(y_train, float)
    lag = m if (m > 1 and len(y) > 2 * m) else 1
    d = np.abs(y[lag:] - y[:-lag])
    s = float(np.mean(d)) if len(d) else np.nan
    return s if s > 0 else np.nan


def interval_score(y, lo, hi, alpha=0.05):
    """Interval score (Winkler) par horizon : largeur + pénalité 2/alpha x dépassement."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return (hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)


def evaluate(y_train, y_test, m, out, alpha=0.05):
    """Mesures d'une prévision `out` (dict mean / lo / hi) sur l'échantillon test."""
    y_train, y_test = np.asarray(y_train, float), np.asarray(y_test, float)
    f = np.asarray(out["mean"], float)
    sc = mase_scale(y_train, m)
    pos = bool(np.all(y_train > 0) and np.all(y_test > 0))
    fc = np.maximum(f, 0) if pos else f
    r = {"mase": float(np.mean(np.abs(y_test - f)) / sc),
         "smape": float(np.mean(200 * np.abs(y_test - fc) / (y_test + fc))) if pos else np.nan,
         "mase_h": np.abs(y_test - f) / sc,
         "neg_forecast": bool(np.any(f <= 0)) if pos else False}
    if out.get("lo") is not None:
        lo, hi = np.asarray(out["lo"], float), np.asarray(out["hi"], float)
        inside = (y_test >= lo) & (y_test <= hi)
        r["coverage"] = float(100 * inside.mean())
        r["coverage_h"] = inside.astype(float)
        r["msis"] = float(np.mean(interval_score(y_test, lo, hi, alpha)) / sc)
        r["width"] = float(np.mean(hi - lo) / sc)
    return r


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
               9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}


def rank_test(err):
    """
    err : DataFrame séries x méthodes (erreur, plus petit = meilleur).
    Renvoie (rangs moyens triés, p-valeur de Friedman, différence critique de Nemenyi à 5 %).
    Deux méthodes dont les rangs moyens diffèrent de moins que CD ne sont pas distinguables.
    """
    from scipy.stats import friedmanchisquare
    e = err.dropna()
    ranks = e.rank(axis=1).mean().sort_values()
    k, n = e.shape[1], e.shape[0]
    p = friedmanchisquare(*[e[c] for c in e.columns]).pvalue if k > 2 else np.nan
    cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
    return ranks, float(p), float(cd)


def paired_test(a, b):
    """Test de Wilcoxon apparié sur les séries : a et b sont les erreurs de deux méthodes."""
    from scipy.stats import wilcoxon
    d = pd.concat([pd.Series(a), pd.Series(b)], axis=1).dropna()
    if len(d) < 5:
        return np.nan
    if np.allclose(d.iloc[:, 0].values, d.iloc[:, 1].values):
        return 1.0                       # aucune différence : rien à tester
    return float(wilcoxon(d.iloc[:, 0], d.iloc[:, 1]).pvalue)


# =============================================================================
# Famille 1 : diagnostic des résidus sur M3
# =============================================================================
def task_residuals(s, model_name):
    from scipy.stats import jarque_bera, kurtosis, skew
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from .estimation import fit_ets
    from .spec import parse_spec
    spec = parse_spec(model_name, s.m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_ets(s.y_train, spec)
        e = np.asarray(fit.residuals, float)
        e = e[np.isfinite(e)]
        e = (e - e.mean()) / (e.std() or 1.0)
        lag = int(max(2, min(10, len(e) // 5)))
        lb = acorr_ljungbox(e, lags=[lag], return_df=True)["lb_pvalue"].iloc[0]
        arch = het_arch(e, nlags=int(max(1, min(4, len(e) // 10))))[1]
    return {"id": s.id, "category": s.category, "model": model_name, "n": s.n,
            "jb_p": float(jarque_bera(e).pvalue), "lb_p": float(lb), "arch_p": float(arch),
            "skew": float(skew(e)), "kurt": float(kurtosis(e))}


def residual_tasks(series, R):
    best = {r["id"]: r["best"] for r in R if "error" not in r}
    return [(s.id, (s, best[s.id])) for s in series if s.id in best]


# =============================================================================
# Familles 1 et 2 : générateurs synthétiques
# =============================================================================
BASES = ["ETS(A,N,N)", "ETS(A,A,N)", "ETS(M,A,N)"]
FAMILY1 = ["gauss", "t3", "t5", "ar1_0.3", "ar1_0.6", "var_jump"]
OUT_OF_CLASS = ["ar2_cycle", "arma11", "markov_regimes"]
STRESS = ["outlier", "level_shift", "trend_break"]
SCENARIO_LABELS = {
    "gauss": "référence : ε iid gaussien", "t3": "ε de Student, 3 ddl", "t5": "ε de Student, 5 ddl",
    "ar1_0.3": "ε autocorrélé AR(1), ρ = 0,3", "ar1_0.6": "ε autocorrélé AR(1), ρ = 0,6",
    "var_jump": "σ multiplié par 3 à mi-parcours",
    "ar2_cycle": "AR(2) pseudo-cyclique", "arma11": "ARMA(1,1) stationnaire",
    "markov_regimes": "2 régimes de Markov (HMM)",
    "outlier": "valeur aberrante (+6 échelles) à la dernière observation",
    "level_shift": "saut de niveau (+5 échelles) à 80 % de la série",
    "trend_break": "rupture de pente à 80 % de la série",
}


def _innovations(kind, n, sigma, rng):
    if kind in ("gauss", "outlier", "level_shift", "trend_break"):
        return rng.normal(0, sigma, n)
    if kind.startswith("t"):
        df = int(kind[1:])
        return sigma * rng.standard_t(df, n) * np.sqrt((df - 2) / df)
    if kind.startswith("ar1_"):
        rho = float(kind.split("_")[1])
        z = rng.normal(0, sigma * np.sqrt(1 - rho ** 2), n)
        u = np.empty(n)
        u[0] = rng.normal(0, sigma)
        for t in range(1, n):
            u[t] = rho * u[t - 1] + z[t]
        return u
    if kind == "var_jump":
        s = np.where(np.arange(n) < n // 2, sigma, 3 * sigma)
        return rng.normal(0, 1, n) * s
    raise ValueError(kind)


def make_series(scenario, base, n, h, seed):
    """Série synthétique de longueur n + h ; renvoie (y, vrai modèle ou None)."""
    from .montecarlo import true_model
    from .recursions import simulate
    rng = np.random.default_rng(seed)
    N = n + h
    if scenario in OUT_OF_CLASS:
        if scenario == "ar2_cycle":                       # racines complexes : pseudo-cycle ~ 12 pas
            x = np.zeros(N + 100)
            for t in range(2, N + 100):
                x[t] = 1.6 * x[t - 1] - 0.9 * x[t - 2] + rng.normal()
            return 100 + x[100:], None
        if scenario == "arma11":
            e = rng.normal(size=N + 100)
            x = np.zeros(N + 100)
            for t in range(1, N + 100):
                x[t] = 0.7 * x[t - 1] + e[t] + 0.5 * e[t - 1]
            return 100 + 3 * x[100:], None
        if scenario == "markov_regimes":
            state, y = 0, np.empty(N)
            for t in range(N):
                if rng.random() > 0.95:
                    state = 1 - state
                y[t] = (100, 115)[state] + rng.normal(0, 3)
            return y, None
    spec, params, x0, sigma = true_model(base)
    eps = _innovations(scenario, N, sigma, rng)
    y = simulate(spec, params, x0, N, innovations=eps)
    if scenario in STRESS:
        sc = float(np.std(np.diff(y[:n]))) or 1.0
        t0 = int(0.8 * n)
        if scenario == "outlier":
            y = y.copy()
            y[n - 1] += 6 * sc
        elif scenario == "level_shift":
            y = y + 5 * sc * (np.arange(N) >= t0)
        elif scenario == "trend_break":
            y = y + 0.5 * sc * np.maximum(np.arange(N) - t0, 0)
        return y, None
    return y, base


def task_synthetic(scenario, base, seed, n, h, methods):
    from .baselines import forecast
    y, true = make_series(scenario, base, n, h, seed)
    y_train, y_test = y[:n], y[n:]
    row = {"scenario": scenario, "base": base, "seed": seed, "true": true,
           "train_positive": bool(np.all(y_train > 0))}
    for meth in methods:
        try:
            out = forecast(meth, y_train, 1, h)
            ev = evaluate(y_train, y_test, 1, out)
            row.update({f"{meth}:{k}": v for k, v in ev.items() if not k.endswith("_h")})
            if meth == "ets":
                row["ets:model"] = out["info"]["model"]
        except Exception as exc:
            row[f"{meth}:error"] = repr(exc)
    return row


def synthetic_tasks(n_series, n=100, h=8, family1_methods=("ets", "naive"),
                    family2_methods=("ets", "ar", "arima", "theta", "kalman", "naive")):
    tasks = []
    for si, sc in enumerate(FAMILY1 + STRESS):
        meth = family1_methods if sc in FAMILY1 else family2_methods
        for bi, base in enumerate(BASES):
            for i in range(n_series):
                seed = 1_000_000 + 10_000 * si + 1000 * bi + i
                tasks.append((f"{sc}|{base}|{i}", (sc, base, seed, n, h, tuple(meth))))
    for si, sc in enumerate(OUT_OF_CLASS):
        for i in range(n_series):
            seed = 2_000_000 + 10_000 * si + i
            tasks.append((f"{sc}|-|{i}", (sc, None, seed, n, h, tuple(family2_methods))))
    return tasks


# =============================================================================
# Famille 2 : comparaison des méthodes sur données réelles
# =============================================================================
COMPARE_METHODS = ["naive", "snaive", "naive2", "theta", "ets", "ar", "arima",
                   "regression", "kalman", "ssa", "mlp"]


def task_compare(s, methods):
    from .baselines import forecast
    row = {"id": s.id, "category": s.category, "n": s.n, "m": s.m, "h": s.h}
    for meth in methods:
        t0 = time.perf_counter()
        try:
            out = forecast(meth, s.y_train, s.m, s.h)
            ev = evaluate(s.y_train, s.y_test, s.m, out)
            row.update({f"{meth}:{k}": v for k, v in ev.items()})
            row[f"{meth}:info"] = out["info"]
        except Exception as exc:
            row[f"{meth}:error"] = repr(exc)
        row[f"{meth}:time"] = time.perf_counter() - t0
    return row


def stratified(series, k, seed=0):
    """k séries par catégorie, tirées dans un ordre aléatoire FIXE : les échantillons sont
    emboîtés (k = 5 est inclus dans k = 50), donc un calcul « full » réutilise le « light »."""
    out = []
    for ci, cat in enumerate(dict.fromkeys(s.category for s in series)):
        g = [s for s in series if s.category == cat]
        order = np.random.default_rng(seed + ci).permutation(len(g))
        out += [g[i] for i in np.sort(order[:min(k, len(g))])]
    return out


def compare_table(done, metric="mase", methods=COMPARE_METHODS, agg="mean"):
    """Moyenne (agg="mean") ou médiane (agg="median") de la métrique par jeu et par méthode."""
    df = as_frame(done)
    cols = {m: f"{m}:{metric}" for m in methods if f"{m}:{metric}" in df}
    g = df.groupby("category")[[c for c in cols.values()]].agg(agg)
    g.columns = list(cols)
    return g


def error_matrix(done, metric="mase", category=None, methods=COMPARE_METHODS):
    df = as_frame(done)
    if category is not None:
        df = df[df["category"].isin([category] if isinstance(category, str) else category)]
    cols = [m for m in methods if f"{m}:{metric}" in df]
    e = df[[f"{m}:{metric}" for m in cols]]
    e.columns = cols
    e.index = df["id"]
    return e


# --------------------------------------------------------------------- NYC taxi
def task_nyc():
    """ETS (m = 7), SARIMA(1,0,1)(1,1,1)_7 et le même avec variables calendaires (ARIMAX)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from .baselines import forecast
    from .datasets import load_nyc_taxi_daily
    s, daily, X = load_nyc_taxi_daily()
    n, h = s.n, s.h
    Xtr, Xte = X.iloc[:n].to_numpy(), X.iloc[n:].to_numpy()
    from .datasets import NYC_EVENTS
    out = {"dates": daily.index, "y": daily.to_numpy(float), "n": n, "h": h,
           "events": NYC_EVENTS, "forecasts": {}}
    for meth in ("ets", "snaive", "theta"):
        out["forecasts"][meth] = forecast(meth, s.y_train, 7, h)
    for name, exog in (("sarima", None), ("arimax", (Xtr, Xte))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = SARIMAX(s.y_train, exog=None if exog is None else exog[0], order=(1, 0, 1),
                        seasonal_order=(1, 1, 1, 7)).fit(disp=False, maxiter=200)
            fc = r.get_forecast(h, exog=None if exog is None else exog[1])
        ci = np.asarray(fc.conf_int(alpha=0.05))
        out["forecasts"][name] = {"mean": np.asarray(fc.predicted_mean), "lo": ci[:, 0], "hi": ci[:, 1],
                                  "info": {"aic": float(r.aic)}}
    out["metrics"] = {k: evaluate(s.y_train, s.y_test, 7, v) for k, v in out["forecasts"].items()}
    # erreur absolue sur les jours d'événements du test (blizzard) contre les autres jours
    ev_days = np.asarray(X.iloc[n:].sum(1) > 0)
    out["event_days_test"] = ev_days
    out["abs_err"] = {k: np.abs(s.y_test - v["mean"]) for k, v in out["forecasts"].items()}
    return out


# =============================================================================
# Hypothèse de positivité
# =============================================================================
POS_STRATEGIES = ["exclude", "paper", "translate_1", "translate_sd", "translate_10sd",
                  "normalize_0.1", "normalize_0.01", "log"]
POS_LABELS = {
    "exclude": "exclure les modèles multiplicatifs (notre règle stricte)",
    "paper": "règle littérale du papier",
    "translate_1": "translation y + c, c = 1 - min(y)",
    "translate_sd": "translation, c = écart-type - min(y)",
    "translate_10sd": "translation, c = 10 écarts-types - min(y)",
    "normalize_0.1": "normalisation dans [ε, 1 + ε], ε = 0,1",
    "normalize_0.01": "normalisation dans [ε, 1 + ε], ε = 0,01",
    "log": "log(y + c) puis ETS additif",
}


def _paths_of(fit, h, n_paths, rng, innovations=None):
    from .recursions import simulate_paths
    if innovations is not None:
        return simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                              innovations=innovations, return_invalid=True)
    return simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                          sigma=np.sqrt(fit.sigma2), rng=rng, return_invalid=True)


def fit_with_strategy(y, m, h, strategy, n_paths=1000, seed=0, level=0.95):
    """
    Applique une stratégie de positivité, ajuste l'algorithme automatique sur la série
    transformée, puis revient à l'échelle d'origine (prévision ET trajectoires simulées).
    """
    from .auto import auto_ets
    from .benchmarks import seasonality_test
    from .spec import admissible_specs
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    m_eff = m if (m > 1 and seasonality_test(y, m)) else 1
    sd = float(np.std(y)) or 1.0
    mn, mx = float(np.min(y)), float(np.max(y))
    specs, admiss = None, "strict"
    if strategy in ("exclude", "paper"):
        fwd, back = (lambda v: v), (lambda v: v)
        admiss = "strict" if strategy == "exclude" else "paper"
    elif strategy.startswith("translate"):
        delta = {"translate_1": 1.0, "translate_sd": sd, "translate_10sd": 10 * sd}[strategy]
        c = delta - min(mn, 0.0)
        fwd, back = (lambda v: v + c), (lambda v: v - c)
    elif strategy.startswith("normalize"):
        e = float(strategy.split("_")[1])
        rg = (mx - mn) or 1.0
        fwd, back = (lambda v: e + (v - mn) / rg), (lambda v: (v - e) * rg + mn)
    elif strategy == "log":
        c = 0.0 if mn > 0 else 1.0 - mn
        fwd, back = (lambda v: np.log(v + c)), (lambda v: np.exp(v) - c)
    else:
        raise ValueError(strategy)
    z = fwd(y)
    if strategy == "log":
        specs = [s for s in admissible_specs(z, m_eff) if s.error == "A" and s.trend != "M"
                 and s.seasonal != "M"]
    res = auto_ets(z, m=m_eff, specs=specs, admissibility=admiss)
    b = res.best
    paths, invalid = _paths_of(b, h, n_paths, rng)
    P = back(paths)
    a = (1 - level) / 2
    lo, hi = np.nanquantile(P, [a, 1 - a], axis=0)
    mean = back(b.forecast(h))
    return {"mean": mean, "lo": lo, "hi": hi,
            "info": {"model": b.spec.name, "invalid": float(np.mean(invalid)),
                     "lower_below_min": bool(np.any(lo < min(mn, 0)))}}


def task_positivity(s, strategies):
    row = {"id": s.id, "category": s.category}
    for st in strategies:
        try:
            out = fit_with_strategy(s.y_train, s.m, s.h, st)
            ev = evaluate(s.y_train, s.y_test, s.m, out)
            row.update({f"{st}:{k}": v for k, v in ev.items() if not k.endswith("_h")})
            row.update({f"{st}:{k}": v for k, v in out["info"].items()})
        except Exception as exc:
            row[f"{st}:error"] = repr(exc)
    return row


def synthetic_positive_series(k, n=100, h=8, seed=0):
    """Séries du tableau 17 qui sortent du domaine positif : ETS(A,M,N) du papier."""
    from .m3data import Series
    out = []
    for i in range(k):
        y, _ = make_series("gauss", "ETS(A,M,N)", n, h, 3_000_000 + seed + i)
        out.append(Series(id=f"AMN{i:03d}", category="synth_AMN", m=1, h=h, y_train=y[:n], y_test=y[n:]))
    return out


# ----------------------------------------------------------------- ε tronqué
TRUNC_CASES = {"ETS(M,N,N)": 0.30, "ETS(M,A,N)": 0.25}   # σ volontairement grand


def task_truncated(name, sigma, seed, n=60, h=12, n_paths=2000):
    """
    Variante « ε tronqué » : le modèle à erreur multiplicative suppose 1 + ε_t > 0. Avec
    ε gaussien et σ grand, des trajectoires (et des données) sortent du domaine. On compare
      - génération : ε ~ N(0, σ²) (papier) contre ε ~ N(0, σ²) tronquée à ε > -1 ;
      - intervalles : trajectoires gaussiennes contre trajectoires tronquées.
    """
    from scipy.stats import truncnorm
    from .estimation import fit_ets
    from .montecarlo import true_model
    from .recursions import simulate
    from .spec import parse_spec
    spec, params, x0, _ = true_model(name)
    rng = np.random.default_rng(seed)
    tn = truncnorm(-1 / sigma, np.inf, loc=0, scale=sigma)
    row = {"model": name, "sigma": sigma, "seed": seed}
    for gen in ("gauss", "trunc"):
        eps = rng.normal(0, sigma, n + h) if gen == "gauss" else tn.rvs(n + h, random_state=rng)
        y = simulate(spec, params, x0, n + h, innovations=eps)
        row[f"{gen}:data_nonpositive"] = bool(np.any(y <= 0))
        y_train, y_test = y[:n], y[n:]
        if np.any(y_train <= 0):
            continue                                      # modèle M inestimable sur ces données
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = fit_ets(y_train, parse_spec(name))
        except Exception:
            row[f"{gen}:fit_failed"] = True               # l'estimation elle-même sort du domaine
            continue
        row[f"{gen}:fit_failed"] = False
        s_hat = float(np.sqrt(fit.sigma2))
        for pk in ("gauss", "trunc"):
            if pk == "gauss":
                paths, inv = _paths_of(fit, h, n_paths, rng)
            else:
                d = truncnorm(-1 / s_hat, np.inf, loc=0, scale=s_hat).rvs((n_paths, h), random_state=rng)
                paths, inv = _paths_of(fit, h, n_paths, rng, innovations=d)
            lo, hi = np.nanquantile(paths, [0.025, 0.975], axis=0)
            row[f"{gen}/{pk}:coverage"] = float(100 * np.mean((y_test >= lo) & (y_test <= hi)))
            row[f"{gen}/{pk}:invalid"] = float(100 * np.mean(inv))
            row[f"{gen}/{pk}:lo_negative"] = bool(np.any(lo <= 0))
            row[f"{gen}/{pk}:width"] = float(np.mean(hi - lo))
    return row


def truncated_tasks(n_series):
    return [(f"{name}|{i}", (name, sig, 4_000_000 + 1000 * j + i))
            for j, (name, sig) in enumerate(TRUNC_CASES.items()) for i in range(n_series)]


# =============================================================================
# Famille 3 : procédure d'estimation et de sélection
# =============================================================================
def load_m3_results(categories=None):
    with open(M3_PKL, "rb") as fh:
        R = pickle.load(fh)
    R = [r for r in R if "error" not in r]
    return [r for r in R if categories is None or r["category"] in categories]


def _smape(y, f, clip=True):
    y, f = np.asarray(y, float), np.asarray(f, float)
    if clip:
        f = np.maximum(f, 0)
    return 200 * np.abs(y - f) / (y + f)


def akaike_analysis(R):
    """Par série : écart d'AIC entre les deux meilleurs modèles et poids d'Akaike du retenu."""
    rows = []
    for r in R:
        a = np.sort([v["aic"] for v in r["models"].values()])
        d = a - a[0]
        w = np.exp(-d / 2)
        w /= w.sum()
        rows.append({"id": r["id"], "category": r["category"], "n_models": len(a),
                     "delta2": d[1] if len(d) > 1 else np.inf, "w_best": w[0],
                     "n_within_2": int(np.sum(d < 2))})
    return pd.DataFrame(rows)


def combination_analysis(R):
    """sMAPE moyen : sélection AIC, combinaison pondérée par les poids d'Akaike, oracle."""
    rows = []
    for r in R:
        names = list(r["models"])
        aic = np.array([r["models"][k]["aic"] for k in names])
        w = np.exp(-(aic - aic.min()) / 2)
        w /= w.sum()
        F = np.array([np.asarray(r["models"][k]["forecast"], float) for k in names])
        best = names[int(np.argmin(aic))]
        errs = {k: np.mean(_smape(r["y_test"], r["models"][k]["forecast"])) for k in names}
        rows.append({"id": r["id"], "category": r["category"],
                     "AIC (sélection)": errs[best],
                     "combinaison (poids d'Akaike)": np.mean(_smape(r["y_test"], w @ F)),
                     "moyenne simple des modèles": np.mean(_smape(r["y_test"], F.mean(0))),
                     "oracle": min(errs.values())})
    return pd.DataFrame(rows)


def n_effect(R, bins=(0, 20, 40, 60, 100, 200)):
    df = combination_analysis(R)
    n = pd.Series({r["id"]: r["n"] for r in R})
    df["n"] = df["id"].map(n)
    df["n (classes)"] = pd.cut(df["n"], bins=list(bins))
    g = df.groupby("n (classes)", observed=True)[["AIC (sélection)", "oracle"]].mean()
    g["écart AIC - oracle"] = g["AIC (sélection)"] - g["oracle"]
    g["séries"] = df.groupby("n (classes)", observed=True).size()
    return g


def trend_divergence(R):
    """Pour le modèle retenu : rapport prévision au dernier horizon / dernière observation."""
    rows = []
    for r in R:
        mod = r["models"][r["best"]]
        f = np.asarray(mod["forecast"], float)
        rows.append({"id": r["id"], "category": r["category"], "trend": r["best"][6],
                     "ratio_H": f[-1] / f[0] if f[0] > 0 else np.nan,
                     "neg": bool(np.any(f <= 0)),
                     "beta_gt_alpha": bool(mod["params"].get("beta", 0) > mod["params"]["alpha"] + 1e-9),
                     "smape": float(np.mean(_smape(r["y_test"], f)))})
    df = pd.DataFrame(rows)
    df["explose (x2 ou /2)"] = (df["ratio_H"] > 2) | (df["ratio_H"] < 0.5)
    return df


def beta_alpha_reselection(R):
    """sMAPE si l'on n'autorise que les ajustements avec beta <= alpha (contrainte moderne)."""
    out = {}
    for cat in dict.fromkeys(r["category"] for r in R):
        rr = [r for r in R if r["category"] == cat]
        e0, e1 = [], []
        for r in rr:
            ok = {k: v for k, v in r["models"].items()
                  if v["params"].get("beta") is None or v["params"]["beta"] <= v["params"]["alpha"] + 1e-9}
            ok = ok or r["models"]
            b0 = min(r["models"], key=lambda k: r["models"][k]["aic"])
            b1 = min(ok, key=lambda k: ok[k]["aic"])
            e0.append(np.mean(_smape(r["y_test"], r["models"][b0]["forecast"])))
            e1.append(np.mean(_smape(r["y_test"], ok[b1]["forecast"])))
        out[cat] = {"AIC": np.mean(e0), "AIC avec β ≤ α": np.mean(e1)}
    return pd.DataFrame(out).T


# ----------------------------------------------------------------- holdout
def task_holdout(s, model_names):
    """Sélection par validation : chaque modèle est réajusté sans les h dernières valeurs
    d'apprentissage, puis noté par son sMAPE sur ces h valeurs."""
    from .estimation import fit_ets
    from .spec import parse_spec
    h = s.h
    y_fit, y_val = s.y_train[:-h], s.y_train[-h:]
    scores = {}
    for name in model_names:
        try:
            spec = parse_spec(name, s.m)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = fit_ets(y_fit, spec).forecast(h)
            scores[name] = float(np.mean(_smape(y_val, f)))
        except Exception:
            continue
    return {"id": s.id, "category": s.category, "scores": scores,
            "holdout_choice": min(scores, key=scores.get) if scores else None}


def holdout_tasks(series, R):
    rmap = {r["id"]: r for r in R}
    return [(s.id, (s, tuple(rmap[s.id]["models"]))) for s in series
            if s.id in rmap and s.n > 2 * s.h + 4]


def holdout_table(done, R):
    rmap = {r["id"]: r for r in R}
    rows = []
    for d in done.values():
        if "error" in d or not d.get("holdout_choice"):
            continue
        r = rmap[d["id"]]
        aic = min(r["models"], key=lambda k: r["models"][k]["aic"])
        rows.append({"category": d["category"],
                     "AIC": np.mean(_smape(r["y_test"], r["models"][aic]["forecast"])),
                     "holdout": np.mean(_smape(r["y_test"], r["models"][d["holdout_choice"]]["forecast"])),
                     "même choix": d["holdout_choice"] == aic})
    df = pd.DataFrame(rows)
    g = df.groupby("category")[["AIC", "holdout"]].mean()
    g["% même modèle"] = 100 * df.groupby("category")["même choix"].mean()
    g.loc["toutes"] = [df["AIC"].mean(), df["holdout"].mean(), 100 * df["même choix"].mean()]
    return g


# ----------------------------------------------------------------- bornes
@contextlib.contextmanager
def param_bounds(lo, hi):
    """Remplace temporairement les bornes [0.1, 0.9] du papier pour alpha, beta, gamma."""
    from . import estimation
    old = estimation.PARAM_BOUNDS
    estimation.PARAM_BOUNDS = (lo, hi)
    try:
        yield
    finally:
        estimation.PARAM_BOUNDS = old


BOUNDS_MODELS = ["ETS(M,A,N)", "ETS(M,M,N)", "ETS(M,D,N)", "ETS(A,D,N)"]


def task_bounds(name, seed, lo, hi, method="amse"):
    from .montecarlo import run_one
    with param_bounds(lo, hi):
        r = run_one(name, 100, seed, method=method, admissibility="paper")
    r["bounds"] = (lo, hi)
    return r


def bounds_tasks(n_series, lo=0.001, hi=0.999, method="amse"):
    return [(f"{name}|{2002 + i}|{method}", (name, 2002 + i, lo, hi, method))
            for name in BOUNDS_MODELS for i in range(n_series)]


# ----------------------------------------------------------------- multistart
def task_multistart(s, model_name, k=6, seed=0):
    from .estimation import fit_ets
    from .recursions import ETSParams
    from .spec import parse_spec
    spec = parse_spec(model_name, s.m)
    rng = np.random.default_rng(seed)
    starts = [None] + [ETSParams(alpha=rng.uniform(0.1, 0.9), beta=rng.uniform(0.1, 0.9),
                                 gamma=rng.uniform(0.1, 0.9), phi=rng.uniform(0.8, 0.98))
                       for _ in range(k)]
    rows = []
    for st in starts:
        try:
            if st is not None and spec.has_trend:
                st = ETSParams(alpha=st.alpha, beta=min(st.beta, st.alpha), gamma=st.gamma,
                               phi=st.phi if spec.damped else 1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = fit_ets(s.y_train, spec, start_params=st)
            rows.append((f.objective, f.lstar, float(np.mean(_smape(s.y_test, f.forecast(s.h))))))
        except Exception:
            continue
    if not rows:
        raise RuntimeError("aucun départ estimable")
    obj = np.array(rows)
    best = int(np.argmin(obj[:, 0]))
    return {"id": s.id, "category": s.category, "model": model_name,
            "obj_default": obj[0, 0], "obj_best": obj[best, 0],
            "gain_rel": float((obj[0, 0] - obj[best, 0]) / abs(obj[0, 0])) if obj[0, 0] else 0.0,
            "smape_default": obj[0, 2], "smape_best": obj[best, 2],
            "smape_spread": float(obj[:, 2].max() - obj[:, 2].min()), "n_starts": len(rows)}


def multistart_tasks(series, R):
    best = {r["id"]: r["best"] for r in R}
    return [(s.id, (s, best[s.id])) for s in series if s.id in best]


# =============================================================================
# Famille 4 : intervalles avec réestimation des paramètres
# =============================================================================
def task_bootstrap(s, model_name, B=40, paths_per=50, seed=0):
    """
    Les intervalles du papier simulent le futur avec θ̂ fixé : l'incertitude d'estimation
    est ignorée. Ici : B séries simulées depuis le modèle ajusté -> B réestimations θ_b ;
    pour chaque θ_b, filtrage des données observées puis paths_per trajectoires futures.
    """
    from .estimation import fit_ets
    from .recursions import ets_filter, simulate, simulate_paths
    from .spec import parse_spec
    spec = parse_spec(model_name, s.m)
    rng = np.random.default_rng(seed)
    h = s.h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_ets(s.y_train, spec)
        sig = float(np.sqrt(fit.sigma2))
        P0, inv0 = simulate_paths(spec, fit.params, fit.final_state, h, B * paths_per, sigma=sig,
                                  rng=rng, return_invalid=True)
        allp, used = [], 0
        for _ in range(B):
            yb = simulate(spec, fit.params, fit.x0, s.n, sigma=sig, rng=rng)
            if not np.all(np.isfinite(yb)) or (spec.is_multiplicative_somewhere and np.any(yb <= 0)):
                continue
            try:
                fb = fit_ets(yb, spec)
            except Exception:
                continue
            fr = ets_filter(spec, fb.params, fb.x0, s.y_train)
            if not fr.valid:
                continue
            sb = float(np.sqrt(np.mean(fr.eps ** 2)))
            allp.append(simulate_paths(spec, fb.params, fr.states[-1], h, paths_per, sigma=sb, rng=rng))
            used += 1
    row = {"id": s.id, "category": s.category, "model": model_name, "B_used": used}
    sc = mase_scale(s.y_train, s.m)
    for name, P in (("fixe", P0), ("réestimé", np.vstack(allp) if allp else None)):
        if P is None:
            continue
        lo, hi = np.nanquantile(P, [0.025, 0.975], axis=0)
        row[f"{name}:coverage"] = float(100 * np.mean((s.y_test >= lo) & (s.y_test <= hi)))
        row[f"{name}:width"] = float(np.mean(hi - lo) / sc)
        row[f"{name}:msis"] = float(np.mean(interval_score(s.y_test, lo, hi)) / sc)
    return row


def bootstrap_tasks(series, R):
    best = {r["id"]: r["best"] for r in R}
    return [(s.id, (s, best[s.id])) for s in series if s.id in best]


# =============================================================================
# Famille 4 : sMAPE contre MASE et couverture, à partir des résultats M3
# =============================================================================
def m3_metric_table(R, series_by_id):
    """sMAPE (borné) et MASE moyens de l'AIC, du BIC, de Naive2 et de l'oracle, par catégorie."""
    rows = []
    for r in R:
        s = series_by_id[r["id"]]
        sc = mase_scale(s.y_train, s.m)
        cand = {"AIC": min(r["models"], key=lambda k: r["models"][k]["aic"]),
                "BIC": min(r["models"], key=lambda k: r["models"][k]["bic"])}
        F = {k: np.asarray(r["models"][v]["forecast"], float) for k, v in cand.items()}
        F["Naive2"] = np.asarray(r["naive2"], float)
        F["oracle sMAPE"] = min((np.asarray(v["forecast"], float) for v in r["models"].values()),
                                key=lambda f: np.mean(_smape(r["y_test"], f)))
        F["oracle MASE"] = min((np.asarray(v["forecast"], float) for v in r["models"].values()),
                               key=lambda f: np.mean(np.abs(r["y_test"] - f)))
        for k, f in F.items():
            rows.append({"category": r["category"], "méthode": k,
                         "sMAPE": float(np.mean(_smape(r["y_test"], f))),
                         "MASE": float(np.mean(np.abs(r["y_test"] - f)) / sc)})
    df = pd.DataFrame(rows)
    return df.pivot_table(index="category", columns="méthode", values=["sMAPE", "MASE"])


def coverage_by_model(R):
    rows = []
    for r in R:
        lo, hi = r["ppi"]
        inside = (r["y_test"] >= lo) & (r["y_test"] <= hi)
        b = r["best"]
        rows.append({"category": r["category"], "erreur": b[4], "tendance": b[6],
                     "saison": b[8], "coverage": 100 * inside.mean()})
    return pd.DataFrame(rows)


# =============================================================================
# Définition des parties et de leurs tailles (partagée par le notebook 04 et le script)
# =============================================================================
#   light : quelques séries, pour vérifier que tout tourne (quelques minutes en tout)
#   full  : tailles retenues pour l'analyse (environ 2 h en tout sur 1 processus)
SIZES = {
    #  partie       light  full    unité
    "residuals":  (5,    150),   # séries M3 par catégorie
    "synthetic":  (3,    100),   # séries par (scénario, modèle de base)
    "compare":    (2,    50),    # séries M3 par catégorie ; santé : voir HEALTH_FULL
    "nyc":        (1,    1),
    "positivity": (2,    60),    # séries par jeu (covid, eeg, hospital, synthétique A,M,N)
    "truncated":  (5,    300),   # séries par cas
    "holdout":    (2,    50),    # séries M3 par catégorie
    "bounds":     (5,    500),   # séries par modèle (mêmes graines que le Monte Carlo du nb 03)
    "multistart": (2,    30),    # séries M3 par catégorie
    "bootstrap":  (2,    40),    # séries annuelles et trimestrielles
}
PART_DOC = {
    "residuals": "famille 1 : tests de normalité, de blancheur et ARCH sur les résidus (M3)",
    "synthetic": "familles 1 et 2 : hypothèses violées, données hors ETS, stress test",
    "compare": "famille 2 : ETS contre les méthodes du cours (M3 + santé)",
    "nyc": "famille 2 : ETS / SARIMA / ARIMAX sur NYC taxi",
    "positivity": "positivité : 8 stratégies sur données avec zéros / négatifs",
    "truncated": "positivité : variante ε tronqué",
    "holdout": "famille 3 : sélection par holdout contre AIC",
    "bounds": "famille 3 : bornes des paramètres relâchées (Monte Carlo)",
    "multistart": "famille 3 : optima locaux",
    "bootstrap": "famille 4 : intervalles avec réestimation des paramètres",
}
PARTS = list(SIZES)


def _health_groups(k):
    from .datasets import load_covid, load_eeg, load_hospital, load_r_series
    full = k >= 10
    sizes = {"hospital": 100 if full else k, "covid": 60 if full else k, "eeg": 15 if full else k}
    out = []
    for g in (load_hospital(), load_covid(), load_eeg()):
        out += stratified(g, sizes[g[0].category])
    return out + load_r_series()


def build_tasks(part, size="light"):
    """Renvoie (tâches, fonction) pour une partie et une taille."""
    from .m3data import load_m3
    k = SIZES[part][0 if size == "light" else 1]
    if part == "synthetic":
        return synthetic_tasks(k), task_synthetic
    if part == "truncated":
        return truncated_tasks(k), task_truncated
    if part == "bounds":
        return bounds_tasks(k), task_bounds
    if part == "nyc":
        return [("nyc", ())], task_nyc
    if part == "positivity":
        from .datasets import load_covid, load_eeg, load_hospital
        S = (synthetic_positive_series(k) + stratified(load_covid(), k) + stratified(load_eeg(), k)
             + stratified(load_hospital(), k))
        return [(s.id, (s, tuple(POS_STRATEGIES))) for s in S], task_positivity
    m3 = load_m3()
    if part == "compare":
        S = stratified(m3, k) + _health_groups(k)
        return [(s.id, (s, tuple(COMPARE_METHODS))) for s in S], task_compare
    R = load_m3_results()
    if part == "bootstrap":
        S = stratified([s for s in m3 if s.category in ("yearly", "quarterly")], k)
        return bootstrap_tasks(S, R), task_bootstrap
    S = stratified(m3, k)
    if part == "residuals":
        return residual_tasks(S, R), task_residuals
    if part == "holdout":
        return holdout_tasks(S, R), task_holdout
    if part == "multistart":
        return multistart_tasks(S, R), task_multistart
    raise ValueError(part)


def run_part(part, size="light", n_jobs=1, verbose=True):
    tasks, func = build_tasks(part, size)
    return run_cached(part, tasks, func, n_jobs=n_jobs, verbose=verbose)


def status():
    """Tableau de l'état du cache : nombre de résultats par partie, erreurs, tailles attendues."""
    rows = {}
    for p in PARTS:
        d = load_part(p)
        rows[p] = {"résultats en cache": len(d), "en erreur": n_errors(d),
                   "taille light": SIZES[p][0], "taille full": SIZES[p][1], "contenu": PART_DOC[p]}
    return pd.DataFrame(rows).T
