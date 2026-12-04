"""
Extensions de l'ETS issues de la littérature (notebook 05, « limites 2 »).

Chaque extension répond à une limite mesurée au notebook 04 :
    ets_ar          famille 1 : innovations autocorrélées   -> ETS + AR(p) sur eps_t
                    (version simple des erreurs ARMA de BATS, De Livera et al. 2011)
    bayes (module bayes.py) famille 1/4 : queues épaisses, hétéroscédasticité, incertitude de theta
    transform       positivité : Box-Cox (lambda de Guerrero 1993) et Yeo-Johnson (2000)
    aicc_analysis   famille 3 : AICc (Hurvich & Tsai 1989 ; Hyndman & Khandakar 2008)
    bagged_ets      famille 3 : bagging (Bergmeir, Hyndman & Benítez 2016)
    nyc_extensions  famille 2 : MSTL + ETS (saisonnalités multiples) et ETSX (régresseurs)

Les tâches (task_*) renvoient des dictionnaires sérialisables et passent par
limits.run_cached(base_dir=paths.EXTENSIONS_DIR) : sauvegarde, reprise, garde-fou mémoire.
"""
import time
import warnings

import numpy as np
import pandas as pd

from .auto import auto_ets
from .benchmarks import seasonality_test
from .estimation import fit_ets
from .limits import evaluate, interval_score, mase_scale
from .recursions import simulate_paths
from .spec import parse_spec

LEVEL = 0.95


def _seasonal_m(y, m):
    return m if (m > 1 and seasonality_test(y, m)) else 1


def _interval(paths, level=LEVEL):
    a = (1 - level) / 2
    lo, hi = np.nanquantile(paths, [a, 1 - a], axis=0)
    return lo, hi


# =============================================================================
# 1. ETS + AR(p) sur les innovations
# =============================================================================
def _fit_ar(u, pmax):
    """AR(p) sans constante sur u, ordre par AIC (moindres carrés conditionnels)."""
    u = np.asarray(u, float)
    n = len(u)
    P = min(pmax, n // 4)
    yy = u[P:]                       # échantillon commun à tous les ordres (comparaison équitable)
    N = len(yy)
    s2 = float(np.mean(yy ** 2))
    best = (N * np.log(s2 + 1e-300), 0, np.zeros(0), float(np.sqrt(s2)))
    for p in range(1, P + 1):
        X = np.column_stack([u[P - j - 1:n - j - 1] for j in range(p)])
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        s2 = float(np.mean((yy - X @ coef) ** 2))
        aic = N * np.log(s2 + 1e-300) + 2 * p
        if aic < best[0]:
            best = (aic, p, coef, float(np.sqrt(s2)))
    return best[1], best[2], best[3]


def _simulate_ar(coef, sigma, last, H, n_paths, rng):
    p = len(coef)
    out = np.empty((n_paths, H))
    hist = np.tile(np.asarray(last[-p:] if p else [], float), (n_paths, 1))
    for h in range(H):
        z = rng.normal(0, sigma, n_paths)
        v = z + (hist[:, ::-1][:, :p] @ coef if p else 0.0)
        out[:, h] = v
        if p:
            hist = np.column_stack([hist[:, 1:], v]) if p > 1 else v[:, None]
    return out


def ets_ar_forecast(y, m, h, spec_name=None, pmax=5, n_paths=2000, seed=0):
    """
    Étape 1 : ETS (modèle donné, ou choisi par AIC) -> innovations normalisées eps_t.
    Étape 2 : AR(p) sur eps_t (p par AIC, p = 0 autorisé : on retombe sur l'ETS).
    Prévision : on simule eps_{n+1..n+h} par l'AR (en partant des derniers eps observés)
    et on les injecte dans la récursion ETS ; moyenne et quantiles des trajectoires.
    Approximation en deux étapes (l'estimation conjointe est celle de BATS).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    m_eff = _seasonal_m(y, m)
    if spec_name is None:
        fit = auto_ets(y, m=m_eff).best
    else:
        spec = parse_spec(spec_name, m)          # modèle retenu au notebook 02 (avec sa période)
        fit = fit_ets(y, spec)
    eps = fit.residuals
    p, coef, s_a = _fit_ar(eps, pmax)
    if p == 0:
        draws = rng.normal(0, np.sqrt(fit.sigma2), (n_paths, h))
    else:
        draws = _simulate_ar(coef, s_a, eps, h, n_paths, rng)
    P = simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths, innovations=draws)
    P0 = simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                        sigma=np.sqrt(fit.sigma2), rng=rng)
    lo, hi = _interval(P)
    lo0, hi0 = _interval(P0)
    return ({"mean": np.nanmean(P, 0), "lo": lo, "hi": hi, "info": {"p": p, "model": fit.spec.name}},
            {"mean": fit.forecast(h), "lo": lo0, "hi": hi0, "info": {"model": fit.spec.name}})


def task_ets_ar(key, y_train, y_test, m, spec_name=None, true=None):
    out_ar, out_ets = ets_ar_forecast(y_train, m, len(y_test), spec_name)
    row = {"key": key, "p": out_ar["info"]["p"], "model": out_ets["info"]["model"], "true": true}
    for name, o in (("ets", out_ets), ("ets_ar", out_ar)):
        ev = evaluate(y_train, y_test, m, o)
        row.update({f"{name}:{k}": v for k, v in ev.items() if not k.endswith("_h")})
    return row


def task_ets_ar_synth(scenario, base, seed, n, h):
    from .limits import make_series
    y, true = make_series(scenario, base, n, h, seed)
    r = task_ets_ar(f"{scenario}|{base}|{seed}", y[:n], y[n:], 1, None, true)
    r.update({"scenario": scenario, "base": base})
    return r


def task_ets_ar_m3(s, best):
    r = task_ets_ar(s.id, s.y_train, s.y_test, s.m, best)
    r.update({"id": s.id, "category": s.category})
    from statsmodels.stats.diagnostic import acorr_ljungbox
    fit = fit_ets(s.y_train, parse_spec(best, s.m))
    lag = min(10, max(2, len(s.y_train) // 5))
    r["lb_p"] = float(acorr_ljungbox(fit.residuals, lags=[lag])["lb_pvalue"].iloc[0])
    return r


# =============================================================================
# 2. Transformations : Box-Cox (Guerrero) et Yeo-Johnson
# =============================================================================
def guerrero_lambda(y, m, bounds=(-1.0, 2.0)):
    """
    Méthode de Guerrero (1993) : on découpe la série en sous-séries de longueur m (2 si m = 1),
    et on choisit lambda qui minimise le coefficient de variation de sd_i / mean_i^(1-lambda).
    """
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, float)
    L = max(m, 2)
    k = len(y) // L
    if k < 2:
        return 1.0
    Z = y[len(y) - k * L:].reshape(k, L)
    mu, sd = Z.mean(1), Z.std(1, ddof=1)
    ok = (mu > 0) & (sd > 0)
    if ok.sum() < 2:
        return 1.0
    mu, sd = mu[ok], sd[ok]

    def cv(lam):
        r = sd / mu ** (1 - lam)
        return np.std(r, ddof=1) / np.mean(r)
    return float(minimize_scalar(cv, bounds=bounds, method="bounded").x)


def boxcox(y, lam):
    y = np.asarray(y, float)
    return np.log(y) if abs(lam) < 1e-8 else (np.sign(y) * np.abs(y) ** lam - 1) / lam


def inv_boxcox(z, lam):
    z = np.asarray(z, float)
    if abs(lam) < 1e-8:
        return np.exp(z)
    v = lam * z + 1
    return np.sign(v) * np.abs(v) ** (1 / lam)


def yeojohnson(y, lam):
    y = np.asarray(y, float)
    out = np.empty_like(y)
    p = y >= 0
    out[p] = np.log1p(y[p]) if abs(lam) < 1e-8 else ((y[p] + 1) ** lam - 1) / lam
    out[~p] = (-np.log1p(-y[~p]) if abs(lam - 2) < 1e-8
               else -((1 - y[~p]) ** (2 - lam) - 1) / (2 - lam))
    return out


def inv_yeojohnson(z, lam):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    p = z >= 0
    out[p] = np.expm1(z[p]) if abs(lam) < 1e-8 else (lam * z[p] + 1) ** (1 / lam) - 1
    out[~p] = (-np.expm1(-z[~p]) if abs(lam - 2) < 1e-8
               else 1 - (1 - (2 - lam) * z[~p]) ** (1 / (2 - lam)))
    return out


def transform_forecast(y, m, h, kind, n_paths=2000, seed=0):
    """
    kind = 'boxcox' (lambda de Guerrero, séries > 0 seulement) ou 'yeojohnson'
    (lambda du maximum de vraisemblance gaussien, scipy ; toutes séries).
    ETS automatique sur la série transformée ; trajectoires simulées ramenées à l'échelle
    d'origine (les quantiles commutent avec une transformation croissante ; la moyenne
    des trajectoires retransformées corrige le biais de retransformation).
    """
    from scipy.stats import yeojohnson as yj_fit
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    m_eff = _seasonal_m(y, m)
    if kind == "boxcox":
        if np.any(y <= 0):
            raise ValueError("Box-Cox : série non strictement positive")
        lam = guerrero_lambda(y, m_eff)
        z = boxcox(y, lam)
        back = lambda v: inv_boxcox(v, lam)  # noqa: E731
    elif kind == "yeojohnson":
        sc = float(np.std(y)) or 1.0       # mise à l'échelle : lambda ne dépend pas de l'unité
        _, lam = yj_fit(y / sc)
        z = yeojohnson(y / sc, lam)
        back = lambda v: sc * inv_yeojohnson(v, lam)  # noqa: E731
    else:
        raise ValueError(kind)
    # Comme BATS / forecast::ets(lambda=) et la stratégie « log » du nb04 : ETS ADDITIF sur la
    # série transformée (les composantes M n'ont pas de sens sur une échelle déjà stabilisée,
    # et z peut être négatif). Prévision ponctuelle = médiane retransformée (biasadj = FALSE,
    # défaut de forecast) ; la moyenne des trajectoires est gardée dans info, mais elle est
    # instable dès que 1/lambda est grand (queue droite explosive).
    from .spec import admissible_specs
    specs = [sp for sp in admissible_specs(z, m_eff) if sp.error == "A" and sp.trend != "M" and sp.seasonal != "M"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(z, m=m_eff, specs=specs).best
        P = back(simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                                sigma=np.sqrt(fit.sigma2), rng=rng))
    P = np.where(np.isfinite(P), P, np.nan)
    lo, hi = _interval(P)
    return {"mean": back(fit.forecast(h)), "lo": lo, "hi": hi,
            "info": {"lambda": float(lam), "model": fit.spec.name,
                     "path_mean": np.nanmean(P, 0)}}


def task_transform(s, kinds=("boxcox", "yeojohnson")):
    row = {"id": s.id, "category": s.category}
    for k in kinds:
        try:
            out = transform_forecast(s.y_train, s.m, s.h, k)
            ev = evaluate(s.y_train, s.y_test, s.m, out)
            row.update({f"{k}:{kk}": v for kk, v in ev.items() if not kk.endswith("_h")})
            row[f"{k}:lambda"] = out["info"]["lambda"]
            row[f"{k}:model"] = out["info"]["model"]
        except Exception as exc:
            row[f"{k}:error"] = repr(exc)
    return row


# =============================================================================
# 3. AICc et variantes du critère, sans réajustement (résultats M3 du notebook 02)
# =============================================================================
def aicc_analysis(R):
    """
    Pour chaque série M3, sélection du modèle par AIC (papier, k = nb de paramètres),
    AIC en comptant les états initiaux, AICc (k ou k + états), BIC, et oracle.
    AICc = AIC + 2k(k+1)/(n-k-1) (Hurvich & Tsai 1989) ; infini si n <= k + 1.
    """
    from .limits import _smape
    rows = []
    for r in R:
        n = r["n"]
        crit = {c: {} for c in ("AIC (papier)", "AIC (+ états)", "AICc", "AICc (+ états)", "BIC")}
        err = {}
        for name, v in r["models"].items():
            k, ks, L = v["k"], v["k_states"], v["lstar"]
            for lab, kk in (("AIC (papier)", k), ("AIC (+ états)", k + ks)):
                crit[lab][name] = L + 2 * kk
            for lab, kk in (("AICc", k), ("AICc (+ états)", k + ks)):
                crit[lab][name] = L + 2 * kk + (2 * kk * (kk + 1) / (n - kk - 1) if n - kk - 1 > 0 else np.inf)
            crit["BIC"][name] = L + k * np.log(n)
            err[name] = float(np.mean(_smape(r["y_test"], v["forecast"])))
        row = {"id": r["id"], "category": r["category"], "n": n}
        for lab, d in crit.items():
            sel = min(d, key=d.get)
            row[lab] = err[sel]
            row[f"{lab}:model"] = sel
        row["oracle"] = min(err.values())
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# 4. ETS bagué (Bergmeir, Hyndman & Benítez 2016)
# =============================================================================
def _loess_trend(z, frac=None):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    n = len(z)
    frac = frac or min(1.0, max(0.3, 7.0 / n))
    return lowess(z, np.arange(n), frac=frac, return_sorted=False)


def mbb(x, block, rng):
    """Moving block bootstrap (Künsch 1989) : blocs de longueur `block` tirés au hasard."""
    n = len(x)
    nb = n // block + 2
    starts = rng.integers(0, max(1, n - block + 1), nb)
    out = np.concatenate([x[s:s + block] for s in starts])
    off = rng.integers(0, block)
    return out[off:off + n]


def bagged_series(y, m, B, rng):
    """
    Les B séries bootstrap de Bergmeir et al. : Box-Cox (lambda de Guerrero) -> STL (m > 1)
    ou loess (m = 1) -> MBB du reste (blocs de 2m, ou 8 si m = 1) -> recomposition ->
    Box-Cox inverse. La série originale est ajoutée (B + 1 séries).
    """
    from statsmodels.tsa.seasonal import STL
    y = np.asarray(y, float)
    lam = guerrero_lambda(y, m) if np.all(y > 0) else 1.0
    lam = float(np.clip(lam, 0.0, 1.0))         # comme Bergmeir et al. : lambda dans [0, 1]
    z = boxcox(y, lam)
    if m > 1 and len(y) >= 2 * m + 1:
        res = STL(z, period=m, robust=True).fit()
        base, rem = res.trend + res.seasonal, res.resid
        block = 2 * m
    else:
        base = _loess_trend(z)
        rem = z - base
        block = min(8, max(2, len(y) // 3))
    out = [y]
    for _ in range(B):
        out.append(inv_boxcox(base + mbb(rem, block, rng), lam))
    return out, lam


def task_bagged(s, best, B=10, seed=0):
    """Prévision ETS de base (papier) contre ETS bagué (moyenne et médiane des B + 1 prévisions)."""
    rng = np.random.default_rng(seed)
    m_eff = _seasonal_m(s.y_train, s.m)
    t0 = time.perf_counter()
    series, lam = bagged_series(s.y_train, m_eff, B, rng)
    F, fails = [], 0
    for yb in series:
        if not np.all(np.isfinite(yb)):
            fails += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                F.append(auto_ets(yb, m=m_eff).best.forecast(s.h))
        except Exception:
            fails += 1
    F = np.array(F)
    base = F[0]
    row = {"id": s.id, "category": s.category, "lambda": lam, "B_ok": len(F) - 1, "fails": fails,
           "time": time.perf_counter() - t0}
    for name, f in (("ets", base), ("bagged_mean", F.mean(0)), ("bagged_median", np.median(F, 0))):
        ev = evaluate(s.y_train, s.y_test, s.m, {"mean": f})
        row[f"{name}:mase"] = ev["mase"]
        row[f"{name}:smape"] = ev["smape"]
    return row


# =============================================================================
# 5. NYC taxi : MSTL + ETS (pas de 30 min) et ETSX (journalier)
# =============================================================================
def _mstl_ets_forecast(y, periods, h, n_paths=1000, seed=0):
    """
    MSTL (Bandara, Hyndman & Bergmeir 2021) : y = tendance + sum_k saison_k + reste.
    La série désaisonnalisée (tendance + reste) est prévue par ETS non saisonnier (24
    modèles -> 6 ici, m = 1) ; chaque saison est prolongée par répétition de son dernier
    cycle (méthode « STLF » de Hyndman). Intervalles : trajectoires ETS + saisons fixes.
    """
    from statsmodels.tsa.seasonal import MSTL
    rng = np.random.default_rng(seed)
    res = MSTL(y, periods=list(periods)).fit()
    seas = np.asarray(res.seasonal).reshape(len(y), -1)
    sa = y - seas.sum(1)
    fut = np.zeros(h)
    for k, p in enumerate(periods):
        last = seas[-p:, k]
        fut += np.array([last[i % p] for i in range(h)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(sa, m=1).best
    P = simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                       sigma=np.sqrt(fit.sigma2), rng=rng) + fut
    lo, hi = _interval(P)
    return {"mean": fit.forecast(h) + fut, "lo": lo, "hi": hi,
            "info": {"model": fit.spec.name}, "seasonal_fit": seas, "sa": sa}


def etsx_forecast(y, X, Xf, m, h, n_iter=5, n_paths=2000, seed=0):
    """
    ETSX par backfitting (Hyndman et al. 2008, ch. 9 ; ici en deux blocs alternés) :
        y_t = x_t' beta + z_t ,  z_t ~ ETS
    beta_0 = MCO de y sur X ; puis répéter : z = y - X beta -> ETS(z) -> mu_t (prévision à un
    pas de z) -> beta = MCO de (y - mu) sur X. La prévision est ETS(z) + Xf beta.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:]
    hist = [beta.copy()]
    m_eff = _seasonal_m(y, m)
    for _ in range(n_iter):
        z = y - X @ beta
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = auto_ets(z, m=m_eff).best
        # y - mu_t = x_t' beta + e_t : MCO sans constante (le niveau ETS porte la moyenne)
        beta = np.linalg.lstsq(X, y - (fit.fitted + X @ beta), rcond=None)[0] + beta
        hist.append(beta.copy())
    z = y - X @ beta
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(z, m=m_eff).best
    xb = np.asarray(Xf, float) @ beta
    P = simulate_paths(fit.spec, fit.params, fit.final_state, h, n_paths,
                       sigma=np.sqrt(fit.sigma2), rng=rng) + xb
    lo, hi = _interval(P)
    return {"mean": fit.forecast(h) + xb, "lo": lo, "hi": hi,
            "info": {"model": fit.spec.name, "beta": beta.tolist(), "beta_path": np.array(hist)}}


def task_nyc_ext():
    """Daily : ETS, ETSX, MSTL(7)+ETS ; 30 min : MSTL(48, 336)+ETS agrégé au jour."""
    from .datasets import NYC_EVENTS, load_nyc_taxi_30min, load_nyc_taxi_daily
    from .limits import load_part
    s, daily, X = load_nyc_taxi_daily()
    n, h = s.n, s.h
    Xa = X.to_numpy(float)
    out = {"dates": daily.index, "y": daily.to_numpy(float), "n": n, "h": h, "forecasts": {}}
    nyc4 = load_part("nyc").get("nyc", {})
    for k in ("ets", "snaive", "arimax"):
        if k in nyc4.get("forecasts", {}):
            out["forecasts"][k] = nyc4["forecasts"][k]
    out["forecasts"]["etsx"] = etsx_forecast(s.y_train, Xa[:n], Xa[n:], 7, h)
    r7 = _mstl_ets_forecast(s.y_train, (7,), h)
    out["forecasts"]["mstl7_ets"] = {k: r7[k] for k in ("mean", "lo", "hi", "info")}
    # 30 minutes : 48 pas par jour, 336 par semaine ; même coupure apprentissage / test
    y30, idx30 = load_nyc_taxi_30min()
    cut = int(np.searchsorted(idx30, daily.index[n]))
    H30 = len(y30) - cut
    r30 = _mstl_ets_forecast(y30[:cut], (48, 336), H30, n_paths=500)
    agg = lambda v: np.asarray(v, float).reshape(-1, 48).sum(1)  # noqa: E731
    out["forecasts"]["mstl_48_336_ets"] = {"mean": agg(r30["mean"]), "lo": None, "hi": None,
                                           "info": r30["info"]}
    out["y30"], out["idx30"], out["cut30"] = y30, idx30, cut
    out["f30"] = {"mean": r30["mean"], "lo": r30["lo"], "hi": r30["hi"]}
    out["mstl30_components"] = r30["seasonal_fit"][-14 * 48:]
    out["metrics"] = {k: evaluate(s.y_train, s.y_test, 7, v) for k, v in out["forecasts"].items()}
    out["event_days_test"] = np.asarray(X.iloc[n:].sum(1) > 0)
    out["events"] = NYC_EVENTS
    return out
