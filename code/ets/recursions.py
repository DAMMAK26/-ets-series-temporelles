"""
Récursions des 24 modèles ETS, fidèles aux tableaux 1 et 2 de Hyndman et al. (2002).

Modèle espace d'état à source d'erreur unique (équations (7)-(8) du papier) :

    y_t = h(x_{t-1}) + k(x_{t-1}) eps_t          eps_t ~ iid N(0, sigma^2)
    x_t = f(x_{t-1}) + g(x_{t-1}) eps_t

avec mu_t = h(x_{t-1}) la prévision à un pas et
    k = 1      pour l'erreur additive        (y_t = mu_t + eps_t)
    k = mu_t   pour l'erreur multiplicative  (y_t = mu_t (1 + eps_t))

Point clé du papier (p. 443) : en écrivant e_t = y_t - mu_t = k eps_t, les équations
d'état sont IDENTIQUES pour les deux types d'erreur. On implémente donc une seule
mise à jour, écrite avec e_t ; seuls la normalisation eps_t = e_t / k et la
vraisemblance dépendent du type d'erreur.

Représentation de l'état après l'instant t :
    l : niveau l_t
    b : pente b_t (0 si pas de tendance)
    S : tableau de longueur m, S[0] = s_t (le plus récent), ..., S[m-1] = s_{t-m+1}
        -> à l'instant t+1, l'indice utilisé est s_{t+1-m} = S[m-1].

Convention du papier pour la tendance amortie (D) :
    mu_t = l_{t-1} + b_{t-1}   (le premier pas n'est PAS amorti)
    F_{t+h} = l_t + (1 + phi + ... + phi^{h-1}) b_t
Cette convention diffère de Gardner (1985) et des implémentations modernes
(statsmodels / R forecast), où mu_t = l_{t-1} + phi b_{t-1}.
"""
from dataclasses import dataclass

import numpy as np

from . import _core
from .spec import ETSSpec


# =============================================================================
# Paramètres et état
# =============================================================================
@dataclass
class ETSParams:
    alpha: float
    beta: float = 0.0
    gamma: float = 0.0
    phi: float = 1.0

    @classmethod
    def from_vector(cls, spec: ETSSpec, theta):
        d = dict(zip(spec.param_names, theta))
        return cls(alpha=d["alpha"], beta=d.get("beta", 0.0),
                   gamma=d.get("gamma", 0.0), phi=d.get("phi", 1.0))

    def to_vector(self, spec: ETSSpec):
        return np.array([getattr(self, n) for n in spec.param_names], dtype=float)


@dataclass
class ETSState:
    l: float
    b: float = 0.0
    S: np.ndarray = None  # S[0] = s_t, ..., S[m-1] = s_{t-m+1}

    def copy(self):
        return ETSState(self.l, self.b, None if self.S is None else self.S.copy())

    @classmethod
    def from_vector(cls, spec: ETSSpec, x0):
        """x0 = (l0, [b0], [s0, s_{-1}, ..., s_{-m+1}]) : vecteur X0 complet du papier."""
        x0 = np.asarray(x0, dtype=float)
        i = 0
        l = x0[i]; i += 1
        b = 0.0
        if spec.has_trend:
            b = x0[i]; i += 1
        S = x0[i:i + spec.m].copy() if spec.has_season else None
        return cls(l, b, S)

    def to_vector(self, spec: ETSSpec):
        v = [self.l]
        if spec.has_trend:
            v.append(self.b)
        if spec.has_season:
            v.extend(self.S.tolist())
        return np.array(v, dtype=float)


# =============================================================================
# Briques élémentaires (tableaux 1 et 2)
# =============================================================================
def _trend_part(spec: ETSSpec, l, b, h, phi):
    """Partie niveau + tendance de la prévision à h pas (tableau 1)."""
    t = spec.trend
    if t == "N":
        return l
    if t == "A":
        return l + h * b
    if t == "M":
        return l * b ** h
    # D : l + (1 + phi + ... + phi^{h-1}) b
    damp = h if phi == 1.0 else (1.0 - phi ** h) / (1.0 - phi)
    return l + damp * b


def _season_for_horizon(spec: ETSSpec, S, h):
    """Indice saisonnier s_{t+h-m} (périodisé pour h > m)."""
    m = spec.m
    return S[m - 1 - ((h - 1) % m)]


def forecast_from_state(spec: ETSSpec, params: ETSParams, state: ETSState, H: int):
    """Prévisions ponctuelles F_{t+1}, ..., F_{t+H} à partir de l'état x_t (tableau 1)."""
    out = np.empty(H)
    for h in range(1, H + 1):
        tp = _trend_part(spec, state.l, state.b, h, params.phi)
        if spec.seasonal == "N":
            out[h - 1] = tp
        else:
            s = _season_for_horizon(spec, state.S, h)
            out[h - 1] = tp + s if spec.seasonal == "A" else tp * s
    return out


def one_step_mean(spec: ETSSpec, params: ETSParams, state: ETSState):
    """mu_t = h(x_{t-1}) : prévision à un pas (colonne 'mu_t' du tableau 2)."""
    return forecast_from_state(spec, params, state, 1)[0]


def update_state(spec: ETSSpec, params: ETSParams, state: ETSState, e: float) -> ETSState:
    """
    x_t = f(x_{t-1}) + g(x_{t-1}) eps_t, écrit avec l'erreur brute e_t = y_t - mu_t
    (tableau 2 où eps_t est remplacé par e_t ; valable pour les deux types d'erreur).
    """
    a, bet, gam, phi = params.alpha, params.beta, params.gamma, params.phi
    l, b = state.l, state.b
    S = state.S
    trend, seas = spec.trend, spec.seasonal

    # q = prévision du niveau "avant observation" (Q_t du tableau 1)
    if trend == "N":
        q = l
    elif trend in ("A", "D"):
        q = l + b
    else:  # 'M'
        q = l * b

    s_old = S[-1] if seas != "N" else None          # s_{t-m}
    s_div = s_old if seas == "M" else 1.0            # division par s_{t-m} si saison multiplicative

    # niveau
    l_new = q + a * e / s_div

    # pente
    if trend == "N":
        b_new = 0.0
    elif trend == "A":
        b_new = b + a * bet * e / s_div
    elif trend == "D":
        b_new = phi * b + a * bet * e / s_div
    else:  # 'M'
        b_new = b + a * bet * e / (s_div * l)

    # saison : s_t = s_{t-m} + gamma e_t        (A)
    #          s_t = s_{t-m} + gamma e_t / q_t  (M)
    if seas == "N":
        S_new = None
    else:
        s_new = s_old + gam * e if seas == "A" else s_old + gam * e / q
        S_new = np.empty_like(S)
        S_new[0] = s_new
        S_new[1:] = S[:-1]

    return ETSState(l_new, b_new, S_new)


def _state_is_valid(spec: ETSSpec, state: ETSState, mu: float) -> bool:
    """Contrôles de domaine pour les composantes multiplicatives."""
    if not np.isfinite(mu) or not np.isfinite(state.l) or not np.isfinite(state.b):
        return False
    if spec.error == "M" and mu <= 0:
        return False
    if spec.trend == "M" and (state.l <= 0 or state.b <= 0):
        return False
    if spec.seasonal == "M" and np.any(state.S <= 0):
        return False
    return True


# =============================================================================
# Filtrage (passage sur les données observées)
# =============================================================================
@dataclass
class FilterResult:
    mu: np.ndarray          # prévisions à un pas mu_t
    e: np.ndarray           # erreurs brutes e_t = y_t - mu_t
    eps: np.ndarray         # innovations normalisées eps_t = e_t / k_t
    k: np.ndarray           # k(x_{t-1}) : 1 (A) ou mu_t (M)
    states: list            # états x_0, x_1, ..., x_n
    multi_step: np.ndarray  # erreurs de prévision à h pas (n x H), NaN si non disponibles
    valid: bool


def ets_filter_py(spec: ETSSpec, params: ETSParams, x0: ETSState, y, H_multi: int = 0) -> FilterResult:
    """
    Fait tourner la récursion sur y_1..y_n à partir de x0.

    H_multi > 0 : calcule aussi, depuis chaque origine t-1, les erreurs de prévision
    à 1..H_multi pas (nécessaire pour le critère AMSE de la section 5).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    mu = np.full(n, np.nan)
    e = np.full(n, np.nan)
    k = np.full(n, np.nan)
    multi = np.full((n, H_multi), np.nan) if H_multi > 0 else None
    states = [x0.copy()]
    state = x0.copy()
    valid = True

    for t in range(n):
        if H_multi > 0:
            f = forecast_from_state(spec, params, state, H_multi)
            hmax = min(H_multi, n - t)
            multi[t, :hmax] = y[t:t + hmax] - f[:hmax]
            mu_t = f[0]
        else:
            mu_t = one_step_mean(spec, params, state)

        if not _state_is_valid(spec, state, mu_t):
            valid = False
            break

        mu[t] = mu_t
        e[t] = y[t] - mu_t
        k[t] = 1.0 if spec.error == "A" else mu_t
        state = update_state(spec, params, state, e[t])
        states.append(state)

    eps = e / k
    return FilterResult(mu, e, eps, k, states, multi, valid)


def ets_filter(spec: ETSSpec, params: ETSParams, x0: ETSState, y, H_multi: int = 0) -> FilterResult:
    """
    Même chose que ets_filter_py (référence Python ci-dessus), via le noyau compilé
    _core.filter_core. Résultats identiques (vérifié dans tests/test_ets.py).
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    err, trend, seas, m = _core.codes(spec)
    S0 = _core.season_array(spec, x0.S)
    mu, e, multi, valid, L, B, SS = _core.filter_core(
        y, err, trend, seas, m, float(params.alpha), float(params.beta), float(params.gamma),
        float(params.phi), float(x0.l), float(x0.b), S0, int(H_multi))
    n_ok = int(np.sum(np.isfinite(L)))           # nombre d'états calculés (x_0 compris)
    states = [ETSState(L[i], B[i] if spec.has_trend else 0.0,
                       SS[i].copy() if spec.has_season else None) for i in range(n_ok)]
    k = np.ones_like(mu) if spec.error == "A" else mu.copy()
    eps = e / k
    return FilterResult(mu, e, eps, k, states, multi if H_multi > 0 else None, bool(valid))


# =============================================================================
# Simulation à partir du modèle génératif
# =============================================================================
def simulate(spec: ETSSpec, params: ETSParams, x0: ETSState, n: int, sigma: float = None,
             rng=None, innovations=None, return_states: bool = False):
    """
    Génère y_1..y_n selon le modèle espace d'état :
        eps_t ~ N(0, sigma^2)  (ou innovations fournies, ex. résidus rééchantillonnés)
        y_t   = mu_t + k_t eps_t
        x_t   = mise à jour avec e_t = k_t eps_t

    Retourne y (et la liste des états si return_states=True).
    En erreur multiplicative, y_t peut être négatif si eps_t < -1 (limite du modèle gaussien).
    """
    rng = np.random.default_rng(rng)
    if innovations is None:
        if sigma is None:
            raise ValueError("donner sigma ou innovations")
        innovations = rng.normal(0.0, sigma, size=n)
    innovations = np.asarray(innovations, dtype=float)

    if not return_states:                      # chemin rapide (noyau compilé)
        err, trend, seas, m = _core.codes(spec)
        paths, _ = _core.simulate_paths_core(
            err, trend, seas, m, float(params.alpha), float(params.beta), float(params.gamma),
            float(params.phi), float(x0.l), float(x0.b), _core.season_array(spec, x0.S),
            np.ascontiguousarray(innovations[:n].reshape(1, -1), dtype=np.float64))
        return paths[0]

    y = np.empty(n)
    state = x0.copy()
    states = [state.copy()]
    for t in range(n):
        mu_t = one_step_mean(spec, params, state)
        k_t = 1.0 if spec.error == "A" else mu_t
        e_t = k_t * innovations[t]
        y[t] = mu_t + e_t
        state = update_state(spec, params, state, e_t)
        states.append(state)
    return (y, states) if return_states else y


def simulate_paths_py(spec: ETSSpec, params: ETSParams, state: ETSState, H: int, n_paths: int,
                      sigma: float = None, residuals=None, rng=None):
    """
    n_paths trajectoires futures {y_{n+1}, ..., y_{n+H}} depuis l'état final x_n
    (section 4.2). Si residuals est donné : bootstrap non paramétrique (rééchantillonnage
    des innovations normalisées eps_t) ; sinon bootstrap paramétrique N(0, sigma^2).
    """
    rng = np.random.default_rng(rng)
    if residuals is not None:
        residuals = np.asarray(residuals, dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        draws = rng.choice(residuals, size=(n_paths, H), replace=True)
    else:
        draws = rng.normal(0.0, sigma, size=(n_paths, H))
    paths = np.empty((n_paths, H))
    for i in range(n_paths):
        paths[i] = simulate(spec, params, state, H, innovations=draws[i])
    return paths


def simulate_paths(spec: ETSSpec, params: ETSParams, state: ETSState, H: int, n_paths: int,
                   sigma: float = None, residuals=None, rng=None, return_invalid: bool = False,
                   innovations=None):
    """
    n_paths trajectoires futures {y_{n+1}, ..., y_{n+H}} depuis l'état final x_n
    (section 4.2), via le noyau compilé. Si residuals est donné : bootstrap non
    paramétrique (rééchantillonnage des eps_t) ; sinon bootstrap paramétrique N(0, sigma^2).

    return_invalid=True renvoie aussi un booléen par trajectoire : True si elle sort du
    domaine du modèle (ex. y < 0 ou l_t < 0 en erreur multiplicative gaussienne).
    Le papier ne traite pas ce cas : on simule tel quel et on mesure.
    innovations : tableau (n_paths, H) d'innovations imposées (ex. Student, gaussienne
                  tronquée à eps > -1), prioritaire sur sigma et residuals.
    """
    rng = np.random.default_rng(rng)
    if innovations is not None:
        draws = np.asarray(innovations, dtype=float)
    elif residuals is not None:
        residuals = np.asarray(residuals, dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        draws = rng.choice(residuals, size=(n_paths, H), replace=True)
    else:
        draws = rng.normal(0.0, sigma, size=(n_paths, H))
    err, trend, seas, m = _core.codes(spec)
    paths, invalid = _core.simulate_paths_core(
        err, trend, seas, m, float(params.alpha), float(params.beta), float(params.gamma),
        float(params.phi), float(state.l), float(state.b), _core.season_array(spec, state.S),
        np.ascontiguousarray(draws, dtype=np.float64))
    return (paths, invalid) if return_invalid else paths
