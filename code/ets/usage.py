"""
Utilisations de l'ETS au-delà de la prévision (notebook 07).

    decompose       niveau / pente / saison filtrés (les états x_t) ; comparés à STL
    impute_ets      valeurs manquantes : filtre avant (mise à jour sautée, e_t = 0 sur les trous)
                    + filtre arrière (même modèle sur la série retournée), combinés avec des poids
                    linéaires dans le trou (plus on est près d'un bord, plus ce bord compte)
    impute_ar       interpolation AR du cours AST4 (algorithme 2) : x_M = argmin ||A x||^2 avec
                    A la matrice de convolution du filtre d'erreur de prédiction (1, a_1..a_p),
                    itérée avec la réestimation des a_i (Janssen et al. 1986)
    lead_time_stock stock de sécurité pour un délai L : quantile de la demande cumulée simulée
                    sum_{h=1}^L y_{n+h} (trajectoires ETS, corrélation entre horizons incluse),
                    comparé à l'approximation normale « indépendante » sigma_1 sqrt(L)
"""
import warnings

import numpy as np

from .auto import auto_ets
from .benchmarks import seasonality_test
from .estimation import fit_ets
from .recursions import ets_filter, one_step_mean, simulate_paths, update_state


def decompose(fit):
    """États filtrés : l_t, b_t et s_t (indice saisonnier courant) pour t = 0..n."""
    st = fit.filter.states
    L = np.array([s.l for s in st])
    B = np.array([s.b for s in st])
    S = np.array([s.S[0] if s.S is not None else np.nan for s in st])
    return {"level": L, "slope": B, "season": S}


def filter_with_gaps(spec, params, x0, y):
    """Filtre avec trous : sur y_t = NaN, prévision mu_t et e_t = 0 (pas de correction)."""
    st = x0.copy()
    MU = np.empty(len(y))
    for t, yt in enumerate(y):
        mu = one_step_mean(spec, params, st)
        MU[t] = mu
        e = 0.0 if not np.isfinite(yt) else yt - mu
        st = update_state(spec, params, st, e)
    return MU


def _linear_fill(y):
    y = np.asarray(y, float).copy()
    idx = np.arange(len(y))
    ok = np.isfinite(y)
    y[~ok] = np.interp(idx[~ok], idx[ok], y[ok])
    return y


def _gap_weights(miss):
    """Poids du filtre AVANT dans chaque trou : (longueur - position) / (longueur + 1)."""
    w = np.zeros(len(miss))
    t = 0
    while t < len(miss):
        if miss[t]:
            s = t
            while t < len(miss) and miss[t]:
                t += 1
            L = t - s
            w[s:t] = (L - np.arange(L)) / (L + 1)
        else:
            t += 1
    return w


def impute_ets(y, m):
    y = np.asarray(y, float)
    miss = ~np.isfinite(y)
    z = _linear_fill(y)
    m_eff = m if (m > 1 and seasonality_test(z, m)) else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(z, m=m_eff).best
        fwd = filter_with_gaps(fit.spec, fit.params, fit.x0, y)
        fb = fit_ets(z[::-1], fit.spec)
        bwd = filter_with_gaps(fb.spec, fb.params, fb.x0, y[::-1])[::-1]
    w = _gap_weights(miss)
    out = y.copy()
    out[miss] = (w * fwd + (1 - w) * bwd)[miss]
    return out, {"model": fit.spec.name}


def impute_ar(y, p=None, n_iter=3):
    y = np.asarray(y, float)
    miss = ~np.isfinite(y)
    z = _linear_fill(y)
    N = len(y)
    p = p or int(min(24, max(2, N // 6)))
    for _ in range(n_iter):
        c = z - z.mean()
        r = np.array([np.dot(c[:N - k], c[k:]) / N for k in range(p + 1)])
        from scipy.linalg import solve_toeplitz
        a = solve_toeplitz(r[:p], r[1:p + 1])          # x_n = sum a_i x_{n-i} + b_n
        filt = np.r_[1.0, -a]
        A = np.zeros((N - p, N))
        for i in range(N - p):
            A[i, i:i + p + 1] = filt[::-1]
        AM, AO = A[:, miss], A[:, ~miss]
        xm = -np.linalg.lstsq(AM, AO @ (z[~miss] - z.mean()), rcond=None)[0] + z.mean()
        z = z.copy()
        z[miss] = xm
    return z, {"p": p}


def make_gaps(n, frac, length, rng, margin=6):
    """Masque de trous : blocs de `length` points couvrant ~frac de la série, loin des bords."""
    miss = np.zeros(n, bool)
    target = int(frac * n)
    tries = 0
    while miss.sum() < target and tries < 1000:
        s = int(rng.integers(margin, n - margin - length))
        if not miss[max(0, s - 2):s + length + 2].any():
            miss[s:s + length] = True
        tries += 1
    return miss


def task_impute(s, frac, length, seed):
    """Erreur d'imputation (MAE / échelle MASE) : ETS, AR (AST4), linéaire, STL + linéaire."""
    from statsmodels.tsa.seasonal import STL
    from .limits import mase_scale
    rng = np.random.default_rng(seed)
    y = np.r_[s.y_train, s.y_test]
    miss = make_gaps(len(y), frac, length, rng)
    yn = y.copy()
    yn[miss] = np.nan
    sc = mase_scale(y, s.m)
    row = {"id": s.id, "category": s.category, "frac": frac, "length": length, "seed": seed}
    lin = _linear_fill(yn)
    meths = {"linéaire": lambda: lin}
    if s.m > 1:
        def stl_lin():
            dec = STL(lin, period=s.m, robust=True).fit()
            sa = yn - dec.seasonal
            return _linear_fill(sa) + dec.seasonal
        meths["STL + linéaire"] = stl_lin
    meths["AR (AST4)"] = lambda: impute_ar(yn)[0]
    meths["ETS avant-arrière"] = lambda: impute_ets(yn, s.m)[0]
    for k, f in meths.items():
        try:
            row[k] = float(np.mean(np.abs(f()[miss] - y[miss])) / sc)
        except Exception as exc:
            row[f"{k}:error"] = repr(exc)
    return row


def lead_time_stock(fit, L, levels=(0.9, 0.95, 0.99), n_paths=4000, seed=0):
    """Stocks à couvrir sur L périodes : quantiles simulés (ETS) et approximation normale naïve."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    P = simulate_paths(fit.spec, fit.params, fit.final_state, L, n_paths, sigma=np.sqrt(fit.sigma2), rng=rng)
    D = P.sum(1)
    f = fit.forecast(L)
    s1 = np.sqrt(fit.sigma2) * (abs(f[0]) if fit.spec.error == "M" else 1.0)
    return {lv: {"ets_sim": float(np.quantile(D, lv)),
                 "normal_indep": float(f.sum() + norm.ppf(lv) * s1 * np.sqrt(L))} for lv in levels}


def task_stock(s, L=3, levels=(0.8, 0.9, 0.95, 0.99)):
    """Taux de service atteint : la demande réalisée sur L périodes est-elle sous le stock ?"""
    m_eff = s.m if (s.m > 1 and seasonality_test(s.y_train, s.m)) else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = auto_ets(s.y_train, m=m_eff).best
    q = lead_time_stock(fit, L, levels)
    D = float(np.sum(s.y_test[:L]))
    row = {"id": s.id, "category": s.category, "model": fit.spec.name, "demand": D}
    for lv, v in q.items():
        for k, st in v.items():
            row[f"{k}:{lv}"] = float(D <= st)
            row[f"{k}:{lv}:stock"] = st
    return row
