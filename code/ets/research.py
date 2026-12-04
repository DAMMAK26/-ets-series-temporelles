"""
Registre des calculs des notebooks 05 (extensions), 06 (en ligne) et 07 (utilisations).

Chaque partie = (dossier de cache, constructeur de tâches, fonction). Exécution par
limits.run_cached : sauvegarde régulière, reprise, garde-fou mémoire, 1 processus.
Tailles : "light" (vérification en quelques minutes) et "full" (analyse).

    python scripts/run_research.py --status
    python scripts/run_research.py --part ets_ar_synth bayes --size full
"""
import numpy as np

from . import paths
from .limits import load_part, run_cached, stratified

PARTS = {
    # nb05 ------------------------------------------------------------------------------
    "irf_boot": "05", "ets_ar_synth": "05", "ets_ar_m3": "05", "bayes": "05", "transform": "05",
    "bagged": "05", "nyc_ext": "05", "monash": "05", "features": "05",
    # nb06 ------------------------------------------------------------------------------
    "rml": "06", "experts": "06", "experts_real": "06", "triggered": "06",
    # nb07 ------------------------------------------------------------------------------
    "impute": "07", "anomaly": "07", "changepoint": "07", "stock": "07",
}
DIRS = {"05": paths.EXTENSIONS_DIR, "06": paths.ONLINE_DIR, "07": paths.USAGE_DIR}
SIZES = {"irf_boot": (1, 6), "ets_ar_synth": (3, 100), "ets_ar_m3": (2, 50), "bayes": (3, 80),
         "transform": (2, 60), "bagged": (2, 50), "nyc_ext": (1, 1), "monash": (3, None),
         "features": (1, 1), "rml": (2, 30), "experts": (2, 20), "experts_real": (2, 40),
         "triggered": (2, 20), "impute": (2, 40), "anomaly": (3, 60), "changepoint": (3, 50),
         "stock": (5, 200)}


def base_dir(part):
    return DIRS[PARTS[part]]


def get(part):
    return load_part(part, base_dir(part))


# =============================================================================
# Tâches propres à ce module
# =============================================================================
IRF_CASES = [("hospital", "H1", None), ("covid", None, None), ("m3", "N1402", None),
             ("m3", "N2000", None), ("m3", "N700", None), ("synth", "ETS(A,A,N)", None)]


def task_irf_boot(source, sid, B=100, H=24):
    """Réponse impulsionnelle d'une série réelle avec bandes bootstrap (incertitude sur theta)."""
    import warnings
    from .auto import auto_ets
    from .irf import girf, irf_bootstrap, is_linear, psi_weights
    from .benchmarks import seasonality_test
    if source == "synth":
        from .montecarlo import simulate_series
        y = simulate_series(sid, 100, np.random.default_rng(0))
        m = 1
    else:
        if source == "m3":
            from .m3data import load_m3
            S = [s for s in load_m3() if s.id == sid]
        elif source == "hospital":
            from .datasets import load_hospital
            S = load_hospital()[:1]
        else:
            from .datasets import load_covid
            S = [s for s in load_covid() if np.all(s.y_train > 0)][:1]
        s = S[0]
        y, m = s.y_train, s.m
    m_eff = m if (m > 1 and seasonality_test(y, m)) else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(y, m=m_eff).best
        sig = float(np.sqrt(fit.sigma2))
        shock = sig          # choc d'UN écart-type d'innovation (absolu en erreur A, relatif en M)
        if is_linear(fit.spec) and fit.spec.error == "A":
            point = psi_weights(fit.spec, fit.params, H) * shock
        else:
            point = girf(fit.spec, fit.params, fit.final_state, H, shock, sig, n_paths=5000)["mean"]
        bands, fails = irf_bootstrap(fit, H, B=B, shock=shock)
    return {"source": source, "sid": sid or "covid", "model": fit.spec.name, "params": fit.params.__dict__,
            "y": y, "point": point, "bands": bands, "fails": fails, "shock": shock}


def task_monash(s, mase_m, methods=("naive", "snaive", "theta", "ets", "arima")):
    """Un jeu Monash : MASE avec l'échelle naïve saisonnière de période mase_m (convention Monash)."""
    import time
    from .baselines import forecast
    row = {"id": s.id, "category": s.category, "n": s.n, "h": s.h}
    y_tr, y_te = s.y_train, s.y_test
    lag = mase_m if len(y_tr) > mase_m else 1
    sc = float(np.mean(np.abs(y_tr[lag:] - y_tr[:-lag])))
    for meth in methods:
        t0 = time.perf_counter()
        try:
            out = forecast(meth, y_tr, s.m, s.h)
            f = out["mean"]
            row[f"{meth}:mase"] = float(np.mean(np.abs(y_te - f)) / sc) if sc > 0 else np.nan
            if out["lo"] is not None:
                row[f"{meth}:coverage"] = float(100 * np.mean((y_te >= out["lo"]) & (y_te <= out["hi"])))
            if meth == "ets":
                row["ets:model"] = out["info"].get("model")
        except Exception as exc:
            row[f"{meth}:error"] = repr(exc)
        row[f"{meth}:time"] = time.perf_counter() - t0
    return row


def task_features():
    from .features import m3_feature_table
    from .m3data import load_m3
    return {"table": m3_feature_table(load_m3())}


# ----------------------------------------------------------------------- nb07 : anomalies
def inject_anomalies(y, rng, n_spikes=3, n_blocks=1, amp=5.0, block_len=4, margin=24):
    """Pics isolés (± amp échelles) et un bloc contigu (décalage de amp/2 sur block_len points)."""
    y = np.asarray(y, float).copy()
    n = len(y)
    sc = float(np.std(np.diff(y))) or 1.0
    lab = np.zeros(n, bool)
    pos = rng.choice(np.arange(margin, n - 2), size=n_spikes, replace=False)
    for p in pos:
        y[p] += rng.choice([-1, 1]) * amp * sc
        lab[p] = True
    for _ in range(n_blocks):
        s = int(rng.integers(margin, n - block_len - 1))
        y[s:s + block_len] += rng.choice([-1, 1]) * amp / 2 * sc
        lab[s:s + block_len] = True
    return y, lab


def anomaly_scores(y, m, n_fit):
    """Scores de chaque méthode (plus grand = plus anormal) ; l'ETS est ajusté sur y[:n_fit]."""
    import warnings
    from .auto import auto_ets
    from .benchmarks import seasonality_test
    from .detection import matrix_profile, med_mad_scores, online_innovations, stl_scores
    m_eff = m if (m > 1 and seasonality_test(y[:n_fit], m)) else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(y[:n_fit], m=m_eff).best
    start = min(n_fit, 2 * max(m_eff, 4))
    out = {}
    z, _, _ = online_innovations(y, fit, start)
    out["ETS (filtre classique)"] = np.abs(z)
    zr, _, _ = online_innovations(y, fit, start, k_robust=3.0)
    out["ETS robuste (Huber, k=3)"] = np.abs(zr)
    out["Med-Mad (fenêtre 12)"] = med_mad_scores(y, 12)
    out["STL + IQR"] = stl_scores(y, max(m, 2))
    L = max(4, min(12, len(y) // 10))
    out[f"matrix profile (L={L})"] = matrix_profile(y, L)
    return out, fit.spec.name, start


def task_anomaly(s, seed):
    from .detection import best_f1_threshold, match_events
    rng = np.random.default_rng(seed)
    y0 = np.r_[s.y_train, s.y_test]
    y, lab = inject_anomalies(y0, rng)
    scores, model, start = anomaly_scores(y, s.m, len(y))
    row = {"id": s.id, "category": s.category, "model": model, "n_anom": int(lab.sum())}
    lab_eval = lab.copy()
    lab_eval[:start] = False
    for k, sc in scores.items():
        sc = np.asarray(sc, float).copy()
        sc[:start] = np.nan
        f1, ap = best_f1_threshold(sc, lab_eval)
        row[f"{k}:bestF1"], row[f"{k}:AP"] = f1, ap
        thr = 3.5 if "ETS" in k or "Med" in k else (3.0 if "STL" in k else np.nanquantile(sc, 0.95))
        pred = np.where(np.nan_to_num(sc) > thr)[0]
        mt = match_events(np.where(lab_eval)[0], pred, margin=1)
        row[f"{k}:F1@seuil"] = mt["f1"]
    return row


# --------------------------------------------------------------------- nb07 : ruptures
def cp_series(family, seed, n=300):
    """
    Séries annotées. 'mean'  : bruit iid autour d'une moyenne constante par morceaux
                               (terrain du coût L2) ;
                      'dynamics' : niveau local ETS(A,N,N) dont alpha et sigma changent par
                               morceaux (alpha in {0.05, 0.6}, sigma in {1, 2.5}) : la MOYENNE ne
                               saute pas, c'est la DYNAMIQUE qui change (terrain du coût ETS).
    """
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, 4))
    cps = np.sort(rng.choice(np.arange(40, n - 40, 10), size=k, replace=False))
    while np.any(np.diff(cps) < 40):
        cps = np.sort(rng.choice(np.arange(40, n - 40, 10), size=k, replace=False))
    bounds = np.r_[0, cps, n]
    y = np.empty(n)
    if family == "mean":
        lev = 0.0
        for i in range(len(bounds) - 1):
            a, b = bounds[i], bounds[i + 1]
            y[a:b] = lev + rng.normal(0, 1, b - a)
            lev += rng.choice([-1, 1]) * rng.uniform(1.5, 3)
    else:
        l = 100.0
        alphas = [0.05, 0.6]
        sig = [1.0, 2.5]
        cur = int(rng.integers(0, 2))
        for i in range(len(bounds) - 1):
            a, b = bounds[i], bounds[i + 1]
            al, sg = alphas[cur], sig[cur]
            for t in range(a, b):
                e = rng.normal(0, sg)
                y[t] = l + e
                l = l + al * e
            cur = 1 - cur
    return y, cps.tolist()


def task_changepoint(family, seed):
    from .detection import cusum, match_events, online_innovations, pelt
    from .estimation import fit_ets
    from .spec import parse_spec
    y, cps = cp_series(family, seed)
    n = len(y)
    row = {"family": family, "seed": seed, "n_cp": len(cps), "cps": cps}
    preds = {}
    preds["PELT L2 (série)"] = pelt(y, "l2")
    preds["PELT rbf (série)"] = pelt(y, "rbf")
    fit = fit_ets(y, parse_spec("A,N,N"), method="mle")
    z = fit.residuals / np.sqrt(fit.sigma2)
    preds["PELT L2 (innovations ETS)"] = pelt(z, "l2")
    preds["PELT normal (innovations ETS)"] = pelt(z, "normal")
    preds["PELT coût ETS (ETS par morceaux)"] = pelt(y, "ets")
    zo, _, _ = online_innovations(y, fit_ets(y[:40], parse_spec("A,N,N"), method="mle"), 40)
    c = cusum(np.nan_to_num(zo))
    preds["CUSUM en ligne (innovations)"] = [int(a) for a in c["alarms"]]
    row["preds"] = preds
    for k, p in preds.items():
        mt = match_events(cps, p, margin=10)
        row[f"{k}:f1"], row[f"{k}:precision"], row[f"{k}:recall"] = mt["f1"], mt["precision"], mt["recall"]
        row[f"{k}:n_pred"] = len(p)
        row[f"{k}:delay"] = float(np.mean(mt["delays"])) if mt["delays"] else np.nan
    row["y"] = y
    return row


# =============================================================================
# Construction des tâches
# =============================================================================
def build_tasks(part, size="light"):
    from . import bayes, extensions as X, online as O, usage as U
    k = SIZES[part][0 if size == "light" else 1]
    if part == "irf_boot":
        cases = IRF_CASES[:2] if size == "light" else IRF_CASES
        return [(f"{s}|{i}", (s, i, 30 if size == "light" else 100)) for s, i, _ in cases], task_irf_boot
    if part == "ets_ar_synth":
        tasks = []
        for si, sc in enumerate(("gauss", "ar1_0.3", "ar1_0.6")):
            for bi, base in enumerate(("ETS(A,N,N)", "ETS(A,A,N)", "ETS(M,A,N)")):
                for i in range(k):
                    seed = 1_000_000 + 10_000 * [0, 3, 4][si] + 1000 * bi + i   # mêmes graines qu'au nb04
                    tasks.append((f"{sc}|{base}|{i}", (sc, base, seed, 100, 8)))
        return tasks, X.task_ets_ar_synth
    if part == "features":
        return [("m3", ())], task_features
    if part == "nyc_ext":
        return [("nyc", ())], X.task_nyc_ext
    if part == "rml":
        return [(f"{mo}|{sc}|{i}", (mo, sc, 7000 + i)) for mo in ("A,N,N", "A,A,N")
                for sc in O.THETA_SCENARIOS for i in range(k)], O.task_rml
    if part == "experts":
        return [(f"{kd}|{i}", (kd, 8000 + i)) for kd in ("season", "trend", "damp") for i in range(k)], O.task_experts
    if part == "triggered":
        return [(f"{sc}|{b}|{i}", (sc, b, 9000 + i)) for sc in O.E3_SCENARIOS
                for b in ("ETS(A,N,N)", "ETS(A,A,N)") for i in range(k)], O.task_triggered
    if part == "changepoint":
        return [(f"{f}|{i}", (f, 11000 + i)) for f in ("mean", "dynamics") for i in range(k)], task_changepoint
    from .datasets import MONASH, MONASH_MASE_M, load_covid, load_eeg, load_hospital, load_monash
    from .limits import load_m3_results, synthetic_positive_series
    from .m3data import load_m3
    if part == "monash":
        tasks = []
        for name in MONASH:
            S = load_monash(name)
            if size == "light":
                S = S[:k]
            elif name == "traffic_weekly":
                S = [S[i] for i in np.sort(np.random.default_rng(0).choice(len(S), 300, replace=False))]
            tasks += [(s.id, (s, MONASH_MASE_M[name])) for s in S]
        return tasks, task_monash
    if part == "transform":
        S = (synthetic_positive_series(k) + stratified(load_covid(), k) + stratified(load_eeg(), k)
             + stratified(load_hospital(), k))
        return [(s.id, (s,)) for s in S], X.task_transform
    if part == "stock":
        S = stratified(load_hospital(), k) + stratified(load_m3(["monthly"]), k)
        return [(s.id, (s,)) for s in S], U.task_stock
    if part == "impute":
        S = stratified(load_hospital(), k) + stratified(load_m3(["monthly"]), k)
        cfg = [(0.1, 1), (0.1, 6), (0.2, 12)]
        return [(f"{s.id}|{f}|{L}", (s, f, L, 12000 + i)) for i, s in enumerate(S) for f, L in cfg], U.task_impute
    if part == "anomaly":
        S = stratified(load_hospital(), k) + stratified(load_m3(["monthly"]), k)
        return [(s.id, (s, 13000 + i)) for i, s in enumerate(S)], task_anomaly
    if part == "experts_real":
        S = stratified(load_m3(["monthly"]), k) + stratified(load_hospital(), k)
        return [(s.id, (s,)) for s in S], O.task_experts_real
    R = load_m3_results()
    best = {r["id"]: r["best"] for r in R}
    m3 = load_m3()
    if part == "ets_ar_m3":
        return [(s.id, (s, best[s.id])) for s in stratified(m3, k)], X.task_ets_ar_m3
    if part == "bagged":
        return [(s.id, (s, best[s.id], 20)) for s in stratified(m3, k)], X.task_bagged
    if part == "bayes":
        ids = list(load_part("bootstrap").keys())
        S = [s for s in m3 if s.id in set(ids)]
        S = S[:k]
        return [(s.id, (s, best[s.id])) for s in S], bayes.task_bayes
    raise ValueError(part)


def run_part(part, size="light", verbose=True):
    tasks, func = build_tasks(part, size)
    return run_cached(part, tasks, func, base_dir=base_dir(part), verbose=verbose,
                      chunk=5 if part in ("monash", "bagged", "bayes", "triggered", "experts") else 20)


def status():
    import pandas as pd
    rows = {}
    for p, nb in PARTS.items():
        d = get(p)
        rows[p] = {"notebook": nb, "en cache": len(d), "erreurs": sum("error" in v for v in d.values()),
                   "light": SIZES[p][0], "full": SIZES[p][1]}
    return pd.DataFrame(rows).T
