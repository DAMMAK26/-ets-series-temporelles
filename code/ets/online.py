"""
Estimation EN LIGNE des modèles ETS (notebook 06, « limites 3 »).

Cadre. Modèle à innovations, paramètres theta, état x :
    y_t = w(theta)' x_{t-1} + e_t ,   x_t = F(theta) x_{t-1} + g(theta) e_t     (modèles linéaires)
Sachant theta et x_0, l'état est une FONCTION DÉTERMINISTE du passé (une seule source
d'erreur) : le filtrage est exact et déjà récursif (O(dim x) par pas). Le problème en ligne
porte donc sur (i) theta, (ii) le choix du modèle, (iii) les ruptures.

(i) Maximum de vraisemblance récursif (RML / « recursive prediction error », Ljung &
    Söderström 1983). Gradient de e_t par rapport à theta par les SENSIBILITÉS
        S_t = dx_t/dtheta = F S_{t-1} + (dF) x_{t-1} + (dg) e_t + g de_t,
        de_t = -(w' S_{t-1} + (dw)' x_{t-1}),
    puis un pas de Gauss-Newton : psi_t = -de_t, R_t = R_{t-1} + gamma_t (psi psi' - R_{t-1}),
        theta_t = Proj[ theta_{t-1} + gamma_t R_t^{-1} psi_t e_t ].
    gamma_t = 1/(t+t0) (Robbins-Monro : convergence si theta constant) ou gamma constant
    (oubli exponentiel : suivi d'un theta qui varie). Proj = projection sur les bornes.
(ii) Experts : K modèles filtrés en parallèle. Poids = filtre forward d'un HMM sur l'indice
    du modèle (cours AST3) : prédiction w_pred = A' w (matrice de transition A) puis mise à
    jour w ∝ w_pred * p_k(y_t). A = I : moyenne bayésienne statique ; A = (1-a) I + a/(K-1)
    hors diagonale : Fixed-Share (Herbster & Warmuth 1998) ; w_pred ∝ w^lambda : DMA
    (Raftery, Kárný & Ettler 2010). Viterbi donne la suite de modèles la plus probable.
(iii) Réestimation déclenchée par un détecteur de rupture (detection.py).
"""
import time
import warnings

import numpy as np

from .estimation import fit_ets
from .irf import linear_matrices
from .recursions import ETSParams, ETSState, ets_filter, one_step_mean, update_state
from .spec import parse_spec


# =============================================================================
# Filtre pas à pas
# =============================================================================
class OnlineETS:
    """Filtre ETS pas à pas (paramètres modifiables entre deux pas)."""

    def __init__(self, spec, params, state):
        self.spec, self.params, self.state = spec, params, state.copy()

    def predict(self):
        return one_step_mean(self.spec, self.params, self.state)

    def step(self, y):
        mu = self.predict()
        e = y - mu
        self.state = update_state(self.spec, self.params, self.state, e)
        return mu, e


def params_from(spec, theta):
    return ETSParams.from_vector(spec, theta)


# =============================================================================
# (i) Maximum de vraisemblance récursif
# =============================================================================
def _derivs(spec, theta, eps=1e-5):
    """dF, dg, dw par différences centrées (exactes : F, g, w sont affines en chaque paramètre)."""
    out = []
    for i in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        Fp, gp, wp = linear_matrices(spec, params_from(spec, tp))
        Fm, gm, wm = linear_matrices(spec, params_from(spec, tm))
        out.append(((Fp - Fm) / (2 * eps), (gp - gm) / (2 * eps), (wp - wm) / (2 * eps)))
    return out


def rml(y, spec, theta0, x0, gain="decreasing", gamma=0.01, t0=20, bounds=(0.01, 0.99),
        R0=None):
    """
    RML pour un modèle linéaire. Renvoie dict : theta (T x p), mu (T,), e (T,).
    gain : 'decreasing' (gamma_t = 1/(t + t0)), 'constant' (gamma_t = gamma) ou 'none' (theta figé).
    """
    y = np.asarray(y, float)
    theta = np.asarray(theta0, float).copy()
    p = len(theta)
    x = x0.to_vector(spec) if isinstance(x0, ETSState) else np.asarray(x0, float).copy()
    S = np.zeros((len(x), p))
    R = np.eye(p) * (R0 if R0 is not None else 1.0)
    lo, hi = bounds
    TH, MU, E = np.empty((len(y), p)), np.empty(len(y)), np.empty(len(y))
    for t, yt in enumerate(y):
        F, g, w = linear_matrices(spec, params_from(spec, theta))
        mu = w @ x
        e = yt - mu
        MU[t], E[t] = mu, e
        if gain != "none":
            D = _derivs(spec, theta)
            psi = np.array([w @ S[:, i] + D[i][2] @ x for i in range(p)])     # = -de/dtheta
            gt = 1.0 / (t + t0) if gain == "decreasing" else gamma
            R = R + gt * (np.outer(psi, psi) - R)
            step = np.linalg.solve(R + 1e-8 * np.eye(p), psi) * e * gt
            S_new = np.empty_like(S)
            for i in range(p):
                dF, dg, dw = D[i]
                S_new[:, i] = F @ S[:, i] + dF @ x + dg * e - g * psi[i]
            S = S_new
        x = F @ x + g * e
        if gain != "none":
            theta = np.clip(theta + step, lo, hi)
        TH[t] = theta
    return {"theta": TH, "mu": MU, "e": E}


def rolling_refit(y, spec, n0, every=25, window=None, method="mle"):
    """
    Réestimation périodique : tous les `every` pas, fit_ets sur la fenêtre (glissante de
    longueur `window`, ou croissante si None), départ à chaud ; l'état est re-filtré sur la
    fenêtre avec les nouveaux paramètres. Renvoie dict : theta (T x p), mu, e, n_fits, time.
    """
    y = np.asarray(y, float)
    t_start = time.perf_counter()
    fit = fit_ets(y[:n0], spec, method=method)
    p = fit.params
    st = fit.final_state
    names = spec.param_names
    T = len(y)
    TH = np.full((T, len(names)), np.nan)
    MU, E = np.full(T, np.nan), np.full(T, np.nan)
    TH[:n0] = p.to_vector(spec)
    n_fits = 1
    for t in range(n0, T):
        if (t - n0) % every == 0 and t > n0:
            a = 0 if window is None else max(0, t - window)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    f = fit_ets(y[a:t], spec, method=method, start_params=p)
                p = f.params
                st = f.final_state
                n_fits += 1
            except Exception:
                pass
        mu = one_step_mean(spec, p, st)
        e = y[t] - mu
        st = update_state(spec, p, st, e)
        MU[t], E[t] = mu, e
        TH[t] = p.to_vector(spec)
    return {"theta": TH, "mu": MU, "e": E, "n_fits": n_fits, "time": time.perf_counter() - t_start}


def simulate_tv(spec, theta_path, x0, sigma, rng):
    """Simulation d'un ETS linéaire à paramètres VARIABLES theta_t (T x p)."""
    T = len(theta_path)
    st = x0.copy()
    y = np.empty(T)
    for t in range(T):
        p = params_from(spec, theta_path[t])
        mu = one_step_mean(spec, p, st)
        e = rng.normal(0, sigma)
        y[t] = mu + e
        st = update_state(spec, p, st, e)
    return y


THETA_SCENARIOS = ("constant", "drift", "jump")


def theta_path(spec, scenario, T):
    """Trajectoire de theta_t : constante, dérive linéaire ou saut à mi-série."""
    base = {"alpha": (0.3, 0.3, 0.2, 0.7), "beta": (0.2, 0.2, 0.1, 0.4)}
    # (constant, constant, début, fin) pour drift/jump
    cols = []
    for n in spec.param_names:
        c, _, a, b = base[n]
        if scenario == "constant":
            cols.append(np.full(T, c))
        elif scenario == "drift":
            cols.append(np.linspace(a, b, T))
        else:
            cols.append(np.where(np.arange(T) < T // 2, a, b))
    return np.column_stack(cols)


def task_rml(model, scenario, seed, T=600, n0=100, sigma=1.0):
    """E1 : RML (décroissant / constant), réestimation glissante et croissante, theta figé."""
    spec = parse_spec(model)
    rng = np.random.default_rng(seed)
    TH = theta_path(spec, scenario, T)
    x0 = ETSState(100.0, 0.5 if spec.has_trend else 0.0)
    y = simulate_tv(spec, TH, x0, sigma, rng)
    fit0 = fit_ets(y[:n0], spec, method="mle")
    th0 = fit0.params.to_vector(spec)
    out = {"model": model, "scenario": scenario, "seed": seed, "true_theta": TH, "y": y, "n0": n0}
    res = {}
    ev = np.arange(n0, T)
    for name, kw in (("RML décroissant", {"gain": "decreasing"}),
                     ("RML constant (0.02)", {"gain": "constant", "gamma": 0.02}),
                     ("theta figé", {"gain": "none"})):
        t0 = time.perf_counter()
        r = rml(y[n0:], spec, th0, fit0.final_state, **kw)
        th = np.vstack([np.tile(th0, (n0, 1)), r["theta"]])
        res[name] = {"theta": th, "e": np.r_[np.full(n0, np.nan), r["e"]], "time": time.perf_counter() - t0}
    for name, kw in (("fenêtre glissante (150)", {"window": 150}), ("fenêtre croissante", {"window": None})):
        r = rolling_refit(y, spec, n0, every=25, **kw)
        res[name] = {"theta": r["theta"], "e": r["e"], "time": r["time"]}
    # oracle : vrais paramètres et vrai état
    st = x0.copy()
    e_or = np.empty(T)
    for t in range(T):
        p = params_from(spec, TH[t])
        mu = one_step_mean(spec, p, st)
        e_or[t] = y[t] - mu
        st = update_state(spec, p, st, e_or[t])
    res["oracle"] = {"theta": TH, "e": e_or, "time": 0.0}
    out["methods"] = res
    out["summary"] = {k: {"mse": float(np.mean(v["e"][ev] ** 2)),
                          "theta_err": float(np.mean(np.abs(v["theta"][ev] - TH[ev]))),
                          "time": v["time"]} for k, v in res.items()}
    return out


# =============================================================================
# (ii) Experts et HMM sur l'indice du modèle
# =============================================================================
EXPERTS = ["A,N,N", "A,A,N", "A,D,N", "A,N,A", "A,A,A", "A,D,A", "M,N,N", "M,N,M"]


class Expert:
    def __init__(self, name, m):
        self.name = name
        self.spec = parse_spec(name, m)
        self.fit = None

    def refit(self, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.fit = fit_ets(y, self.spec, method="mle")
        self.state = self.fit.final_state
        self.s2 = float(self.fit.sigma2)

    def predict(self):
        mu = one_step_mean(self.spec, self.fit.params, self.state)
        sd = np.sqrt(self.s2) * (abs(mu) if self.spec.error == "M" else 1.0)
        return mu, max(sd, 1e-9)

    def update(self, y, mu, lam_var=0.98):
        e = y - mu
        self.state = update_state(self.spec, self.fit.params, self.state, e)
        z2 = (e / mu) ** 2 if self.spec.error == "M" else e ** 2
        self.s2 = lam_var * self.s2 + (1 - lam_var) * z2       # variance suivie (EWMA)


def run_experts(y, m, n0, experts=EXPERTS, refit_every=50, window=None):
    """
    Filtre les K experts en ligne et renvoie, pour t >= n0 : prévisions mu (T x K), écarts-types,
    log-densités prédictives gaussiennes (T x K). Les experts sont réestimés tous les
    `refit_every` pas sur la fenêtre (croissante si window=None) : le CHOIX entre modèles est
    l'objet de l'étude, les paramètres de chaque expert suivent une réestimation périodique.
    """
    y = np.asarray(y, float)
    T = len(y)
    E = []
    for name in experts:
        sp = parse_spec(name, m)
        if sp.has_season and m < 2:
            continue
        if sp.is_multiplicative_somewhere and np.any(y[:n0] <= 0):
            continue
        ex = Expert(name, m)
        try:
            ex.refit(y[:n0])
            E.append(ex)
        except Exception:
            pass
    K = len(E)
    MU, SD, LL = (np.full((T, K), np.nan) for _ in range(3))
    for t in range(n0, T):
        if refit_every and (t - n0) % refit_every == 0 and t > n0:
            a = 0 if window is None else max(0, t - window)
            for ex in E:
                try:
                    ex.refit(y[a:t])
                except Exception:
                    pass
        for k, ex in enumerate(E):
            mu, sd = ex.predict()
            MU[t, k], SD[t, k] = mu, sd
            LL[t, k] = -0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * ((y[t] - mu) / sd) ** 2
            ex.update(y[t], mu)
    return {"names": [ex.name for ex in E], "mu": MU, "sd": SD, "ll": LL}


def hmm_weights(LL, scheme="fixed_share", a=0.01, lam=0.99):
    """
    Poids filtrés w_t (avant observation de y_t : poids PRÉDICTIFS, utilisables pour prévoir).
    scheme : 'bayes' (A = I), 'fixed_share' (taux de basculement a), 'dma' (oubli lambda).
    LL : T x K log-densités (NaN avant n0). Renvoie W_pred (T x K) et W_post (T x K).
    """
    T, K = LL.shape
    w = np.full(K, 1.0 / K)
    Wp, Wq = np.full((T, K), np.nan), np.full((T, K), np.nan)
    for t in range(T):
        if not np.all(np.isfinite(LL[t])):
            continue
        if scheme == "fixed_share":
            wp = (1 - a) * w + a * (1 - w) / max(K - 1, 1) if K > 1 else w.copy()
        elif scheme == "dma":
            wp = w ** lam
            wp /= wp.sum()
        else:
            wp = w
        Wp[t] = wp
        lw = np.log(wp + 1e-300) + LL[t]
        lw -= lw.max()
        w = np.exp(lw)
        w /= w.sum()
        Wq[t] = w
    return Wp, Wq


def viterbi(LL, a=0.01):
    """Suite de modèles la plus probable (HMM, matrice Fixed-Share, loi initiale uniforme)."""
    ok = np.all(np.isfinite(LL), axis=1)
    L = LL[ok]
    T, K = L.shape
    logA = np.full((K, K), np.log(a / max(K - 1, 1)))
    np.fill_diagonal(logA, np.log(1 - a))
    delta = -np.log(K) + L[0]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        cand = delta[:, None] + logA
        back[t] = np.argmax(cand, axis=0)
        delta = cand[back[t], np.arange(K)] + L[t]
    path = np.empty(T, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    out = np.full(len(LL), -1)
    out[np.where(ok)[0]] = path
    return out


def window_aic_choice(y, LL, MU, names, m, n0, every=25, window=100):
    """Resélection périodique par AIC sur fenêtre glissante (modèles réestimés sur la fenêtre)."""
    T = len(y)
    choice = np.full(T, -1)
    cur = 0
    for t in range(n0, T):
        if (t - n0) % every == 0:
            a = max(0, t - window)
            best, bv = cur, np.inf
            for k, nm in enumerate(names):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        f = fit_ets(y[a:t], parse_spec(nm, m), method="mle")
                    if f.aic < bv:
                        best, bv = k, f.aic
                except Exception:
                    pass
            cur = best
        choice[t] = cur
    return choice


def combine(MU, W):
    return np.nansum(MU * W, axis=1)


def switching_series(kind, T=400, t0=200, seed=0, m=12):
    """
    Séries dont la STRUCTURE change à t0 : niveau local (A,N,N) puis
    'season'  : apparition d'une saison additive d'amplitude 4 sigma,
    'trend'   : apparition d'une pente de 0.15 sigma par pas,
    'damp'    : pente qui s'éteint (tendance puis plateau).
    """
    rng = np.random.default_rng(seed)
    sp = parse_spec("A,N,N")
    from .recursions import simulate
    y = simulate(sp, ETSParams(0.2), ETSState(100.0), T, sigma=1.0, rng=rng)
    t = np.arange(T)
    if kind == "season":
        y = y + 4.0 * np.sin(2 * np.pi * t / m) * (t >= t0)
    elif kind == "trend":
        y = y + 0.15 * np.maximum(t - t0, 0)
    elif kind == "damp":
        y = y + 0.15 * np.minimum(t, t0)
    return y


def task_experts(kind, seed, T=400, t0=200, n0=100, m=12):
    y = switching_series(kind, T, t0, seed, m)
    r = run_experts(y, m, n0)
    out = {"kind": kind, "seed": seed, "y": y, "t0": t0, "n0": n0, "names": r["names"],
           "mu": r["mu"], "ll": r["ll"]}
    # AIC hors ligne figé : modèle choisi sur y[:n0]
    aics = []
    for nm in r["names"]:
        try:
            aics.append(fit_ets(y[:n0], parse_spec(nm, m), method="mle").aic)
        except Exception:
            aics.append(np.inf)
    sel_static = int(np.argmin(aics))
    preds = {"AIC figé (hors ligne)": r["mu"][:, sel_static]}
    for sch, kw in (("bayes", {}), ("fixed_share", {"a": 0.01}), ("dma", {"lam": 0.98})):
        Wp, Wq = hmm_weights(r["ll"], sch, **kw)
        preds[{"bayes": "moyenne bayésienne", "fixed_share": "Fixed-Share (a=0.01)",
               "dma": "DMA (lambda=0.98)"}[sch]] = combine(r["mu"], Wp)
        out[f"W_{sch}"] = Wq
    ch = window_aic_choice(y, r["ll"], r["mu"], r["names"], m, n0)
    preds["AIC sur fenêtre (100, tous les 25)"] = np.array(
        [r["mu"][t, ch[t]] if ch[t] >= 0 else np.nan for t in range(T)])
    out["viterbi"] = viterbi(r["ll"])
    out["window_choice"] = ch
    out["preds"] = preds
    ev_post = np.arange(t0, T)
    ev_all = np.arange(n0, T)
    best_fixed = np.nanmin([np.mean((y[ev_all] - r["mu"][ev_all, k]) ** 2) for k in range(len(r["names"]))])
    out["summary"] = {k: {"mse_post": float(np.mean((y[ev_post] - v[ev_post]) ** 2)),
                          "mse_all": float(np.mean((y[ev_all] - v[ev_all]) ** 2)),
                          "regret": float(np.mean((y[ev_all] - v[ev_all]) ** 2) - best_fixed)}
                      for k, v in preds.items()}
    return out


def task_experts_real(s):
    """Origine glissante sur une série réelle : experts lancés à mi-série, prévision à un pas."""
    y = np.r_[s.y_train, s.y_test]
    m = s.m
    n0 = max(len(y) // 2, 3 * m)
    r = run_experts(y, m, n0, refit_every=12)
    T = len(y)
    aics = []
    for nm in r["names"]:
        try:
            aics.append(fit_ets(y[:n0], parse_spec(nm, m), method="mle").aic)
        except Exception:
            aics.append(np.inf)
    preds = {"AIC figé (hors ligne)": r["mu"][:, int(np.argmin(aics))]}
    for sch, lab, kw in (("bayes", "moyenne bayésienne", {}), ("fixed_share", "Fixed-Share (a=0.01)", {"a": 0.01}),
                         ("dma", "DMA (lambda=0.98)", {"lam": 0.98})):
        preds[lab] = combine(r["mu"], hmm_weights(r["ll"], sch, **kw)[0])
    ev = np.arange(n0, T)
    from .limits import mase_scale
    sc = mase_scale(y[:n0], m)
    row = {"id": s.id, "category": s.category, "K": len(r["names"])}
    for k, v in preds.items():
        row[k] = float(np.mean(np.abs(y[ev] - v[ev])) / sc)
    return row


# =============================================================================
# (iii) Réestimation déclenchée par une rupture
# =============================================================================
POLICIES = ("jamais", "périodique (25)", "à chaque pas", "CUSUM", "BOCPD")


def _refit(y, a, t, m):
    """Resélection complète (algorithme du papier : 24 modèles, AMSE, AIC) sur y[a:t]."""
    from .auto import auto_ets
    from .benchmarks import seasonality_test
    seg = y[a:t]
    mm = m if (m > 1 and len(seg) >= 3 * m and seasonality_test(seg, m)) else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return auto_ets(seg, m=mm).best


def run_policy(y, n0, policy, m=1, min_len=30, every=25):
    """
    Prévision à un pas en ligne avec une politique de réestimation :
      jamais        : modèle et paramètres choisis sur y[:n0] ; seul l'état est filtré ensuite ;
      périodique    : resélection sur toute l'histoire tous les `every` pas ;
      à chaque pas  : ré-ajustement des paramètres du modèle courant à chaque pas (départ à chaud),
                      resélection du modèle tous les `every` pas ;
      CUSUM / BOCPD : à l'alarme, on estime le début de la rupture tau ; la resélection est faite
                      sur y[tau:] dès que min_len points postérieurs à tau sont disponibles
                      (une réestimation sur 3 points serait pire que pas de réestimation).
    Les alarmes levées pendant qu'une réestimation est en attente sont ignorées.
    """
    from .detection import bocpd as _bocpd
    y = np.asarray(y, float)
    T = len(y)
    t_start = time.perf_counter()
    fit = _refit(y, 0, n0, m)
    spec, p, st, s2 = fit.spec, fit.params, fit.final_state, float(fit.sigma2)
    MU = np.full(T, np.nan)
    alarms, n_fits, pending = [], 1, None
    sp = sm = 0.0
    lz = n0
    zs, z_t0 = [], n0
    for t in range(n0, T):
        mu = one_step_mean(spec, p, st)
        MU[t] = mu
        e = y[t] - mu
        scale = np.sqrt(s2) * (abs(mu) if spec.error == "M" else 1.0)
        z = e / max(scale, 1e-12)
        st = update_state(spec, p, st, e)
        refit_from = None
        if policy == "périodique (25)" and (t + 1 - n0) % every == 0:
            refit_from = 0
        elif policy == "à chaque pas":
            if (t + 1 - n0) % every == 0:
                refit_from = 0
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        f = fit_ets(y[:t + 1], spec, start_params=p)
                    p, st, s2 = f.params, f.final_state, float(f.sigma2)
                    n_fits += 1
                except Exception:
                    pass
        elif policy in ("CUSUM", "BOCPD") and pending is None:
            tau = None
            if policy == "CUSUM":
                sp, sm = max(0.0, sp + z - 0.5), max(0.0, sm - z - 0.5)
                if sp == 0 and sm == 0:
                    lz = t + 1
                if sp > 5 or sm > 5:
                    tau = lz
            else:
                zs.append(z)
                if len(zs) > 15:
                    r = _bocpd(np.array(zs), hazard=1 / 100, threshold=0.5)
                    if len(r["alarms"]) and r["alarms"][-1] == len(zs) - 1:
                        tau = t + 1 - 5
            if tau is not None:
                alarms.append(t)
                pending = (tau, max(t + 1, tau + min_len))
        if pending is not None and t + 1 >= pending[1]:
            refit_from = pending[0]
        if refit_from is not None:
            try:
                f = _refit(y, max(0, refit_from), t + 1, m)
                spec, p, st, s2 = f.spec, f.params, f.final_state, float(f.sigma2)
                n_fits += 1
            except Exception:
                pass
            if pending is not None:
                pending, sp, sm, lz, zs = None, 0.0, 0.0, t + 1, []
    return {"mu": MU, "alarms": alarms, "n_fits": n_fits, "time": time.perf_counter() - t_start}


E3_SCENARIOS = ("level_shift", "trend_break", "season_appears", "var_jump")


def break_series(scenario, base, seed, n=240, t0_frac=0.6, m=12):
    """Série d'un modèle du tableau 17 avec une rupture à t0 = 0.6 n (amplitudes en écarts-types
    des différences avant rupture)."""
    from .montecarlo import true_model
    from .recursions import simulate
    spec, params, x0, sigma = true_model(base)
    rng = np.random.default_rng(seed)
    y = simulate(spec, params, x0, n, sigma=sigma, rng=rng)
    t0 = int(t0_frac * n)
    sc = float(np.std(np.diff(y[:t0]))) or 1.0
    tt = np.arange(n)
    if scenario == "level_shift":
        y = y + 4 * sc * (tt >= t0)
    elif scenario == "trend_break":
        y = y + 0.3 * sc * np.maximum(tt - t0, 0)
    elif scenario == "season_appears":
        y = y + 2.5 * sc * np.sin(2 * np.pi * tt / m) * (tt >= t0)
    elif scenario == "var_jump":
        y = y.copy()
        y[t0:] += rng.normal(0, 2 * sc, n - t0)
    return y, t0


def task_triggered(scenario, base, seed, n=240):
    y, t0 = break_series(scenario, base, seed, n)
    m = 12 if scenario == "season_appears" else 1
    n0 = int(0.35 * n)
    from .limits import mase_scale
    sc = mase_scale(y[:n0], 1)
    out = {"scenario": scenario, "base": base, "seed": seed, "t0": t0, "n0": n0, "y": y, "policies": {}}
    for pol in POLICIES:
        r = run_policy(y, n0, pol, m=m)
        pre, post = np.arange(n0, t0), np.arange(t0, n)
        out["policies"][pol] = {
            "mae_pre": float(np.mean(np.abs(y[pre] - r["mu"][pre])) / sc),
            "mae_post": float(np.mean(np.abs(y[post] - r["mu"][post])) / sc),
            "alarms": r["alarms"], "n_fits": r["n_fits"], "time": r["time"],
            "delay": (min([a for a in r["alarms"] if a >= t0], default=np.nan) - t0),
            "false_alarms": int(sum(a < t0 for a in r["alarms"])), "mu": r["mu"]}
    return out
