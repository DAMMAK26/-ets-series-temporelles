"""
Réponses impulsionnelles des modèles ETS et lecture « filtre » du lissage exponentiel
(notebooks 05 et 07).

Modèles linéaires (tendance N, A ou D ; saison N ou A). En écrivant l'erreur brute
e_t = y_t - mu_t, les équations d'état sont affines (convention du papier, recursions.py) :

    y_t = w' x_{t-1} + e_t
    x_t = F x_{t-1} + g e_t

où x = (l, [b], [s_t, ..., s_{t-m+1}]). On obtient (F, g, w) EXACTEMENT en évaluant
recursions.update_state / one_step_mean sur la base canonique (les fonctions sont
linéaires), ce qui respecte toutes les conventions du papier (pente mise à jour par
alpha*beta*e, premier pas non amorti pour D).

    réponse impulsionnelle   psi_0 = 1,  psi_j = w' F^{j-1} g   (j >= 1)
    variance de prévision    v_h = sigma^2 (1 + sum_{j=1}^{h-1} psi_j^2)   (erreur A)
    matrice d'actualisation  D = F - g w'   :  x_t = D x_{t-1} + g y_t
    poids de lissage         mu_{t+1} = sum_j k_j y_{t-j},  k_j = w' D^j g
    réponse en fréquence     K(w) = sum_j k_j e^{-i w j} = w' (I - D e^{-i w})^{-1} g

« Prévisibilité » (Hyndman, Akram & Archibald 2008) : les valeurs propres de D sont dans le
disque unité, ce qui garantit que les poids k_j décroissent et que l'état initial s'oublie.

Modèles non linéaires (une composante M, ou erreur M) : réponse impulsionnelle
GÉNÉRALISÉE (Koop, Pesaran & Potter 1996), par simulation avec des tirages communs :
    GIRF(h; delta, x) = E[y_{t+h} | eps_t = eps + delta, x] - E[y_{t+h} | x].
"""
import numpy as np

from .estimation import fit_ets
from .recursions import ETSState, one_step_mean, simulate, simulate_paths, update_state


# =============================================================================
# Forme linéaire (F, g, w)
# =============================================================================
def is_linear(spec):
    return spec.trend in ("N", "A", "D") and spec.seasonal in ("N", "A")


def _basis_state(spec, v):
    return ETSState.from_vector(spec, v)


def state_dim(spec):
    return 1 + int(spec.has_trend) + (spec.m if spec.has_season else 0)


def linear_matrices(spec, params):
    """(F, g, w) de la forme espace d'état linéaire en erreur brute e_t (voir le module)."""
    if not is_linear(spec):
        raise ValueError(f"{spec.name} n'est pas linéaire (composante M)")
    k = state_dim(spec)
    zero = _basis_state(spec, np.zeros(k))
    F = np.empty((k, k))
    w = np.empty(k)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = 1.0
        st = _basis_state(spec, ei)
        F[:, i] = update_state(spec, params, st, 0.0).to_vector(spec)
        w[i] = one_step_mean(spec, params, st)
    g = update_state(spec, params, zero, 1.0).to_vector(spec)
    return F, g, w


def psi_weights(spec, params, H):
    """psi_0..psi_{H-1} : réponse de y_{t+j} à une erreur brute unitaire e_t."""
    F, g, w = linear_matrices(spec, params)
    psi = np.empty(H)
    psi[0] = 1.0
    v = g.copy()
    for j in range(1, H):
        psi[j] = w @ v
        v = F @ v
    return psi


def forecast_variance(spec, params, sigma2, H):
    """v_h, h = 1..H, pour l'erreur additive : sigma^2 (1 + sum_{j<h} psi_j^2)."""
    psi = psi_weights(spec, params, H)
    return sigma2 * np.cumsum(psi ** 2)


def discount_matrix(spec, params):
    F, g, w = linear_matrices(spec, params)
    return F - np.outer(g, w)


def is_forecastable(spec, params, tol=1e-10):
    """Valeurs propres de D dans le disque unité (strictement, à tol près)."""
    return bool(np.max(np.abs(np.linalg.eigvals(discount_matrix(spec, params)))) < 1 - tol)


def smoothing_weights(spec, params, J):
    """k_0..k_{J-1} : poids de y_t, y_{t-1}, ... dans la prévision à un pas mu_{t+1}."""
    F, g, w = linear_matrices(spec, params)
    D = F - np.outer(g, w)
    k = np.empty(J)
    v = g.copy()
    for j in range(J):
        k[j] = w @ v
        v = D @ v
    return k


def frequency_response(spec, params, omegas):
    """K(omega) = w' (I - D e^{-i omega})^{-1} g : gain complexe du filtre y -> mu_{t+1}."""
    F, g, w = linear_matrices(spec, params)
    D = F - np.outer(g, w)
    I = np.eye(len(g))
    out = np.empty(len(omegas), dtype=complex)
    for i, om in enumerate(omegas):
        out[i] = w @ np.linalg.solve(I - D * np.exp(-1j * om), g)
    return out


def arima_psi(ar, ma, d, H):
    """Poids psi d'un ARIMA(p,d,q) : (1-B)^d phi(B) y = theta(B) e (signes statsmodels)."""
    from statsmodels.tsa.arima_process import arma2ma
    ar_poly = np.r_[1.0, -np.asarray(ar, float)]
    for _ in range(d):
        ar_poly = np.convolve(ar_poly, [1.0, -1.0])
    return arma2ma(ar_poly, np.r_[1.0, np.asarray(ma, float)], lags=H)


# =============================================================================
# Réponse impulsionnelle généralisée (tous les modèles)
# =============================================================================
def girf(spec, params, state, H, shock, sigma, n_paths=5000, seed=0, mode="add"):
    """
    GIRF par simulation avec tirages communs.
    shock : taille du choc sur eps_t (unités de eps : absolues en erreur A, relatives en M).
    mode  : 'add'  -> eps_t + shock (différence exacte psi_j * shock pour un modèle linéaire)
            'set'  -> eps_t = shock (définition de Koop et al. avec conditionnement)
    Renvoie dict : mean (H,), se (H,) erreur standard Monte Carlo, q05/q95 de la différence
    trajectoire par trajectoire, base (moyenne sans choc), n_invalid.
    """
    rng = np.random.default_rng(seed)
    draws = rng.normal(0.0, sigma, size=(n_paths, H))
    shocked = draws.copy()
    shocked[:, 0] = shocked[:, 0] + shock if mode == "add" else shock
    base, inv0 = simulate_paths(spec, params, state, H, n_paths, innovations=draws, return_invalid=True)
    shk, inv1 = simulate_paths(spec, params, state, H, n_paths, innovations=shocked, return_invalid=True)
    ok = ~(inv0 | inv1) & np.all(np.isfinite(base) & np.isfinite(shk), axis=1)
    diff = (shk - base)[ok]
    return {"mean": diff.mean(0), "se": diff.std(0, ddof=1) / np.sqrt(len(diff)),
            "q05": np.quantile(diff, 0.05, axis=0), "q95": np.quantile(diff, 0.95, axis=0),
            "base": base[ok].mean(0), "n_invalid": int((~ok).sum())}


# =============================================================================
# Incertitude d'estimation : bootstrap paramétrique
# =============================================================================
def irf_bootstrap(fit, H, B=200, seed=0, shock=1.0, n_paths=2000):
    """
    Bandes de la réponse impulsionnelle dues à l'estimation de theta.
    Pour b = 1..B : simuler une série de même longueur depuis (theta_hat, x0_hat), réestimer
    LE MÊME modèle (même critère, même initialisation), recalculer la réponse
    (psi * shock si linéaire et erreur A, GIRF sinon, au dernier état filtré).
    Renvoie (tableau B_ok x H, nombre d'échecs).
    """
    rng = np.random.default_rng(seed)
    spec, n = fit.spec, fit.n_obs
    sigma = np.sqrt(fit.sigma2)
    out, fails = [], 0
    for b in range(B):
        y = simulate(spec, fit.params, fit.x0, n, sigma=sigma, rng=rng)
        if not np.all(np.isfinite(y)) or (spec.is_multiplicative_somewhere and np.any(y <= 0)):
            fails += 1
            continue
        try:
            fb = fit_ets(y, spec, method=fit.method, init=fit.init)
        except Exception:
            fails += 1
            continue
        if is_linear(spec) and spec.error == "A":
            out.append(shock * psi_weights(spec, fb.params, H))
        else:
            r = girf(spec, fb.params, fb.final_state, H, shock, np.sqrt(fb.sigma2),
                     n_paths=n_paths, seed=int(rng.integers(1 << 31)))
            out.append(r["mean"])
    return np.array(out), fails
