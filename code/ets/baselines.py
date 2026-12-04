"""
Méthodes de prévision concurrentes de l'ETS (notebook 04, familles 2 et 4).

Interface commune :  forecast(method, y, m, h, level=0.95, **kw) -> dict
    mean : prévision ponctuelle (h,)
    lo, hi : intervalle de prévision à `level` (None si la méthode n'en fournit pas)
    info : petit dictionnaire (ordre retenu, etc.)

Méthodes (et lien avec le cours « ML for time series ») :
    naive, snaive    : marche aléatoire / saisonnière (références)
    naive2           : Naive2 de M3 (marche aléatoire sur série désaisonnalisée)
    theta            : méthode Theta (Assimakopoulos & Nikolopoulos, 2000), gagnante de M3
    ets              : notre algorithme automatique (papier : AMSE, init full, AIC)
    ar               : AR(p), ordre par AIC (cours 3 : AR, Levinson-Durbin), avec d par KPSS
    arima            : ARIMA « léger » : d par KPSS, (p, q) dans {0,1,2}^2 par AIC
                       (cours 3 : Box-Jenkins) — au lieu d'un auto-ARIMA complet, trop coûteux
    regression       : modèle tendance + saison par moindres carrés (cours 3 et 4)
    kalman           : modèle structurel (niveau local ou tendance locale) estimé par
                       filtre de Kalman (cours 3) — l'autre grande famille espace d'état
    ssa              : prévision récurrente par Singular Spectrum Analysis (cours 4)
    mlp              : perceptron multicouche sur fenêtres de retards (sklearn ; pas de
                       torch : trop lourd pour la machine, et cf. « How NOT to use DL for
                       time series », cours 0)

Saisonnalité (sauf ets, snaive, regression) : comme Naive2 / Theta dans M3, on
désaisonnalise par décomposition classique si le test ACF à 90 % de M3 la détecte
(multiplicative si la série est > 0, additive sinon), on prévoit, puis on resaisonnalise.
Les intervalles sont resaisonnalisés de la même façon (approximation usuelle).
"""
import warnings

import numpy as np

from .benchmarks import naive2_forecast, seasonality_test
from .initialization import centered_moving_average

Z95 = 1.959963984540054


# =============================================================================
# Désaisonnalisation commune
# =============================================================================
class Deseason:
    def __init__(self, y, m, force=None):
        y = np.asarray(y, float)
        self.m, self.n = m, len(y)
        self.on = (seasonality_test(y, m) if force is None else force) and m > 1 and len(y) >= 2 * m
        self.mult = bool(np.all(y > 0))
        if not self.on:
            self.idx = None
            self.y = y
            return
        f = centered_moving_average(y, m)
        r = y / f if self.mult else y - f
        idx = np.array([np.nanmean(r[j::m]) for j in range(m)])
        idx = idx * m / idx.sum() if self.mult else idx - idx.mean()
        self.idx = idx
        s = np.array([idx[t % m] for t in range(self.n)])
        self.y = y / s if self.mult else y - s

    def back(self, f):
        if f is None or not self.on:
            return f
        f = np.asarray(f, float)
        s = np.array([self.idx[(self.n + k) % self.m] for k in range(len(f))])
        return f * s if self.mult else f + s


def _ndiffs_kpss(y, max_d=1, alpha=0.05):
    """Nombre de différenciations par test KPSS (comme auto.arima), limité à max_d."""
    from statsmodels.tsa.stattools import kpss
    d, x = 0, np.asarray(y, float)
    while d < max_d and len(x) > 10:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                p = kpss(x, regression="c", nlags="auto")[1]
            except Exception:
                break
        if p >= alpha:
            break
        x, d = np.diff(x), d + 1
    return d


def _sarimax_best(y, orders, d, h, level):
    """Ajuste SARIMAX(p, d, q) pour chaque (p, q) et garde le meilleur AIC."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    best, best_aic = None, np.inf
    trend = "c" if d == 0 else "t"          # constante si d = 0, dérive si d = 1
    for p, q in orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = SARIMAX(y, order=(p, d, q), trend=trend).fit(disp=False, maxiter=60)
            # garde-fou : une optimisation dégénérée (log-vraisemblance ~ 0, AIC = 2k) peut gagner
            # l'AIC avec des prévisions explosives (vu sur 4 séries Monash) -> candidat rejeté
            rng_y = float(np.ptp(y)) or 1.0
            f_chk = np.asarray(r.forecast(h))
            if (not np.all(np.isfinite(f_chk)) or np.max(np.abs(f_chk - y[-1])) > 20 * rng_y
                    or abs(r.llf) < 1e-8):
                continue
            if np.isfinite(r.aic) and r.aic < best_aic:
                best, best_aic = (r, (p, d, q)), r.aic
        except Exception:
            continue
    if best is None:
        raise RuntimeError("aucun ARIMA estimable")
    r, order = best
    fc = r.get_forecast(h)
    ci = np.asarray(fc.conf_int(alpha=1 - level))
    return np.asarray(fc.predicted_mean), ci[:, 0], ci[:, 1], {"order": order, "aic": best_aic}


# =============================================================================
# Méthodes
# =============================================================================
def _naive(y, m, h, level):
    y = np.asarray(y, float)
    e = np.diff(y)
    s = np.std(e, ddof=1) if len(e) > 1 else 0.0
    mean = np.full(h, y[-1])
    w = Z95 * s * np.sqrt(np.arange(1, h + 1))
    return mean, mean - w, mean + w, {}


def _snaive(y, m, h, level):
    y = np.asarray(y, float)
    if m < 2 or len(y) < 2 * m:
        return _naive(y, m, h, level)
    last = y[-m:]
    mean = np.array([last[k % m] for k in range(h)])
    e = y[m:] - y[:-m]
    s = np.std(e, ddof=1)
    w = Z95 * s * np.sqrt(np.floor(np.arange(h) / m) + 1)
    return mean, mean - w, mean + w, {}


def _naive2(y, m, h, level):
    return np.asarray(naive2_forecast(y, m, h), float), None, None, {}


def _theta(y, m, h, level):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    y = np.asarray(y, float)
    ds = Deseason(y, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ThetaModel(ds.y, period=1, deseasonalize=False).fit()
        mean = np.asarray(r.forecast(h))
        ci = np.asarray(r.prediction_intervals(h, alpha=1 - level))
    return ds.back(mean), ds.back(ci[:, 0]), ds.back(ci[:, 1]), {"seasonal": ds.on}


def _ets(y, m, h, level, method="amse", init="full", n_paths=1000, seed=0, admissibility="strict"):
    from .auto import auto_ets
    from .recursions import simulate_paths
    y = np.asarray(y, float)
    m_eff = m if (m > 1 and seasonality_test(y, m)) else 1
    res = auto_ets(y, m=m_eff, method=method, init=init, admissibility=admissibility)
    b = res.best
    mean = b.forecast(h)
    paths = simulate_paths(b.spec, b.params, b.final_state, h, n_paths, sigma=np.sqrt(b.sigma2),
                           rng=np.random.default_rng(seed))
    a = (1 - level) / 2
    lo, hi = np.nanquantile(paths, [a, 1 - a], axis=0)
    return mean, lo, hi, {"model": b.spec.name}


def _ar(y, m, h, level, pmax=None):
    """Ordre p par AIC sur des AR estimés par moindres carrés (rapide), puis un seul SARIMAX(p, d, 0)."""
    from statsmodels.tsa.ar_model import ar_select_order
    ds = Deseason(y, m)
    d = _ndiffs_kpss(ds.y)
    x = np.diff(ds.y, d) if d else ds.y
    pmax = pmax or int(min(12, max(1, len(x) // 5)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lags = ar_select_order(x, maxlag=pmax, ic="aic", trend="c").ar_lags
    p = int(max(lags)) if lags else 0
    mean, lo, hi, info = _sarimax_best(ds.y, [(p, 0)], d, h, level)
    return ds.back(mean), ds.back(lo), ds.back(hi), info


def _arima(y, m, h, level):
    ds = Deseason(y, m)
    d = _ndiffs_kpss(ds.y)
    orders = [(p, q) for p in range(3) for q in range(3)]
    mean, lo, hi, info = _sarimax_best(ds.y, orders, d, h, level)
    return ds.back(mean), ds.back(lo), ds.back(hi), info


def _regression(y, m, h, level):
    """y_t = a + b t + somme des indicatrices saisonnières + bruit (moindres carrés)."""
    import statsmodels.api as sm
    y = np.asarray(y, float)
    n = len(y)

    def design(t):
        cols = [np.ones_like(t, dtype=float), t.astype(float)]
        if m > 1:
            cols += [(t % m == j).astype(float) for j in range(1, m)]
        return np.column_stack(cols)

    t = np.arange(n)
    r = sm.OLS(y, design(t)).fit()
    pr = r.get_prediction(design(np.arange(n, n + h))).summary_frame(alpha=1 - level)
    return (pr["mean"].to_numpy(), pr["obs_ci_lower"].to_numpy(), pr["obs_ci_upper"].to_numpy(),
            {"slope": float(r.params[1])})


def _kalman(y, m, h, level):
    """Modèle structurel : niveau local ou tendance locale (choix par AIC), filtre de Kalman."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    ds = Deseason(y, m)
    best = None
    for spec in ("llevel", "lltrend"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = UnobservedComponents(ds.y, level=spec).fit(disp=False, maxiter=100)
            if best is None or r.aic < best[0].aic:
                best = (r, spec)
        except Exception:
            continue
    if best is None:
        raise RuntimeError("modèle structurel non estimable")
    r, spec = best
    fc = r.get_forecast(h)
    ci = np.asarray(fc.conf_int(alpha=1 - level))
    return ds.back(np.asarray(fc.predicted_mean)), ds.back(ci[:, 0]), ds.back(ci[:, 1]), {"level": spec}


def _ssa(y, m, h, level, L=None, var_share=0.9, rmax=10):
    """
    SSA récurrente (Golyandina) : matrice de trajectoire L x K, SVD, on garde r composantes
    (part de variance >= var_share), reconstruction par moyenne diagonale, puis formule
    de récurrence linéaire (LRF) pour prolonger la série.
    """
    y = np.asarray(y, float)
    n = len(y)
    L = L or int(min(max(2 * m, 12), n // 2))
    K = n - L + 1
    X = np.column_stack([y[i:i + L] for i in range(K)])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    share = np.cumsum(s ** 2) / np.sum(s ** 2)
    r = int(min(rmax, np.searchsorted(share, var_share) + 1, L - 1))
    Ur = U[:, :r]
    Xr = (Ur * s[:r]) @ Vt[:r]
    rec = np.zeros(n)
    cnt = np.zeros(n)
    for j in range(K):
        rec[j:j + L] += Xr[:, j]
        cnt[j:j + L] += 1
    rec /= cnt
    pi = Ur[-1, :]
    nu2 = float(pi @ pi)
    if nu2 >= 1:
        raise RuntimeError("SSA : verticalité >= 1, récurrence indéfinie")
    R = (Ur[:-1, :] @ pi) / (1 - nu2)          # coefficients de la LRF (longueur L - 1)
    z = list(rec)
    for _ in range(h):
        z.append(float(np.dot(R, z[-(L - 1):])))
    return np.array(z[n:]), None, None, {"L": L, "r": r}


def _mlp(y, m, h, level, n_lags=None, hidden=(32,), seed=0):
    """MLP local sur la série désaisonnalisée et standardisée, prévision récursive."""
    from sklearn.neural_network import MLPRegressor
    ds = Deseason(y, m)
    x = ds.y
    mu, sd = x.mean(), x.std() or 1.0
    z = (x - mu) / sd
    p = n_lags or int(min(max(2 * m, 6), max(2, len(z) // 4)))
    Xl = np.column_stack([z[i:len(z) - p + i] for i in range(p)])
    yl = z[p:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = MLPRegressor(hidden_layer_sizes=hidden, max_iter=800, random_state=seed,
                           alpha=1e-3, learning_rate_init=1e-2).fit(Xl, yl)
    hist = list(z[-p:])
    out = []
    for _ in range(h):
        v = float(net.predict(np.array(hist[-p:])[None, :])[0])
        out.append(v)
        hist.append(v)
    return ds.back(np.array(out) * sd + mu), None, None, {"lags": p}


METHODS = {
    "naive": _naive, "snaive": _snaive, "naive2": _naive2, "theta": _theta, "ets": _ets,
    "ar": _ar, "arima": _arima, "regression": _regression, "kalman": _kalman,
    "ssa": _ssa, "mlp": _mlp,
}
CHEAP = ["naive", "snaive", "naive2", "theta", "regression", "ssa"]      # < 0,1 s par série
COSTLY = ["ets", "ar", "arima", "kalman", "mlp"]                          # 0,2 à 2 s par série


def forecast(method, y, m, h, level=0.95, **kw):
    mean, lo, hi, info = METHODS[method](np.asarray(y, float), m, h, level, **kw)
    mean = np.asarray(mean, float)
    if lo is not None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return {"mean": mean, "lo": lo, "hi": hi, "info": info}
