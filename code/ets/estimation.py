"""
Estimation des paramètres et des états initiaux : section 4 du papier.

Critères d'ajustement disponibles (section 5) :
    'mle'   : L*(theta, X0) = n log( sum e_t^2 / k_t^2 ) + 2 sum log|k_t|      (équation (9))
              = -2 log L conditionnelle, constantes éliminées, sigma^2 concentré
    'mse'   : erreur quadratique moyenne à un pas
    'mape'  : erreur absolue moyenne en pourcentage à un pas
    'amse'  : (MSE_1 + MSE_2 + MSE_3) / 3, MSE_k = MSE des erreurs à k pas
    'sigma' : variance résiduelle sigma^2 = moyenne des eps_t^2 (eps_t = e_t / k_t)

Contraintes (section 4) :
    0.1 <= alpha, beta, gamma <= 0.9      beta <= phi <= 1
    indices saisonniers initiaux : somme 0 (saison A) ou m (saison M)

Stratégies d'initialisation (fin de la section 5) :
    'heuristic' : X0 fixé aux valeurs de la section 4.1, on n'optimise que theta
    'two_stage' : (1) theta avec X0 heuristique fixé ; (2) X0 avec theta fixé
                  (le papier minimise l'AMSE à l'étape 2, ce qui correspond à method='amse')
    'full'      : theta et X0 optimisés conjointement (choix retenu par les auteurs pour M3)

Sélection : AIC = L*(theta_hat, X0_hat) + 2p, p = nombre de paramètres de theta.
Le papier calcule l'AIC avec les paramètres obtenus par le critère d'ajustement choisi
(AMSE dans leurs expériences finales), même si ce n'est pas le maximum de vraisemblance.
"""
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .initialization import initial_params, initial_states
from .recursions import (ETSParams, ETSState, ets_filter, forecast_from_state,
                         simulate_paths)
from . import _core
from .spec import ETSSpec

_DUMMY_S = np.zeros(1)

PARAM_BOUNDS = (0.1, 0.9)   # bornes du papier pour alpha, beta, gamma
PHI_MAX = 1.0               # beta <= phi <= 1 (section 4)
METHODS = ("mle", "mse", "mape", "amse", "sigma")
INIT_STRATEGIES = ("heuristic", "two_stage", "full")
_BAD = 1e12                 # valeur renvoyée quand la récursion sort du domaine


# =============================================================================
# Critères
# =============================================================================
def lstar(fr) -> float:
    """L* de l'équation (9) : 2 x (-log vraisemblance conditionnelle), constantes éliminées."""
    n = len(fr.e)
    return n * np.log(np.sum(fr.eps ** 2)) + 2.0 * np.sum(np.log(np.abs(fr.k)))


def objective_value(fr, y, method: str) -> float:
    if not fr.valid:
        return _BAD
    if method == "mle":
        val = lstar(fr)
    elif method == "mse":
        val = np.mean(fr.e ** 2)
    elif method == "mape":
        val = 100.0 * np.mean(np.abs(fr.e / y))
    elif method == "amse":
        val = np.mean([np.nanmean(fr.multi_step[:, h] ** 2) for h in range(fr.multi_step.shape[1])])
    elif method == "sigma":
        val = np.mean(fr.eps ** 2)
    else:
        raise ValueError(f"méthode inconnue : {method}")
    return float(val) if np.isfinite(val) else _BAD


# =============================================================================
# Passage vecteur d'optimisation <-> (theta, X0)
# =============================================================================
class _Packer:
    """
    Vecteur optimisé z = [theta libre | X0 libre (mis à l'échelle)].

    theta : alpha, beta, gamma dans [0.1, 0.9] ; phi est reparamétré
            phi = beta + u (PHI_MAX - beta), u dans [0, 1], pour garantir beta <= phi <= 1.
    X0    : l0, b0, s_0, ..., s_{-m+2} ; le dernier indice saisonnier est déduit de la
            contrainte de normalisation. Mise à l'échelle pour un gradient numérique stable.
    """

    def __init__(self, spec: ETSSpec, y, x0_ref: ETSState, opt_theta: bool, opt_states: bool,
                 theta_fixed: ETSParams = None, x0_fixed: ETSState = None):
        self.spec = spec
        self.opt_theta = opt_theta
        self.opt_states = opt_states
        self.theta_fixed = theta_fixed
        self.x0_fixed = x0_fixed
        sd = float(np.std(y)) or 1.0
        # échelles des états libres
        sc = [max(abs(x0_ref.l), sd)]
        if spec.has_trend:
            sc.append(1.0 if spec.trend == "M" else sd)
        if spec.has_season:
            sc.extend([1.0 if spec.seasonal == "M" else sd] * (spec.m - 1))
        self.state_scale = np.array(sc, dtype=float)

    # -------------------------------------------------------------- theta
    def theta_to_free(self, p: ETSParams):
        out = []
        for name in self.spec.param_names:
            if name == "phi":
                out.append((p.phi - p.beta) / (PHI_MAX - p.beta))
            else:
                out.append(getattr(p, name))
        return out

    def free_to_theta(self, z):
        d = dict(zip(self.spec.param_names, z))
        beta = d.get("beta", 0.0)
        phi = beta + d["phi"] * (PHI_MAX - beta) if "phi" in d else 1.0
        return ETSParams(alpha=d["alpha"], beta=beta, gamma=d.get("gamma", 0.0), phi=phi)

    def theta_bounds(self):
        return [(0.0, 1.0) if n == "phi" else PARAM_BOUNDS for n in self.spec.param_names]

    # ------------------------------------------------------------- états
    def states_to_free(self, x: ETSState):
        v = [x.l]
        if self.spec.has_trend:
            v.append(x.b)
        if self.spec.has_season:
            v.extend(x.S[:-1].tolist())
        return np.array(v) / self.state_scale

    def free_to_states(self, z):
        v = np.asarray(z) * self.state_scale
        i = 0
        l = v[i]; i += 1
        b = 0.0
        if self.spec.has_trend:
            b = v[i]; i += 1
        S = None
        if self.spec.has_season:
            free = v[i:i + self.spec.m - 1]
            last = -free.sum() if self.spec.seasonal == "A" else self.spec.m - free.sum()
            S = np.r_[free, last]
        return ETSState(l, b, S)

    # ------------------------------------------------------------ global
    def pack(self, p: ETSParams, x: ETSState):
        parts = []
        if self.opt_theta:
            parts.append(self.theta_to_free(p))
        if self.opt_states:
            parts.append(self.states_to_free(x))
        return np.concatenate([np.asarray(q, dtype=float) for q in parts])

    def unpack(self, z):
        i = 0
        if self.opt_theta:
            k = self.spec.n_params
            p = self.free_to_theta(z[:k]); i = k
        else:
            p = self.theta_fixed
        x = self.free_to_states(z[i:]) if self.opt_states else self.x0_fixed
        return p, x

    def bounds(self):
        b = []
        if self.opt_theta:
            b += self.theta_bounds()
        if self.opt_states:
            b += [(None, None)] * self.spec.n_free_states
        return b


def _normalize_seasonal(spec: ETSSpec, x: ETSState) -> ETSState:
    if not spec.has_season:
        return x
    x = x.copy()
    if spec.seasonal == "A":
        x.S = x.S - x.S.mean()
    else:
        x.S = x.S * spec.m / x.S.sum()
    return x


def _start_value(spec, y, p, x, method):
    err, trend, seas, m = _core.codes(spec)
    return _core.objective_core(np.ascontiguousarray(y, dtype=np.float64), err, trend, seas, m,
                                p.alpha, p.beta, p.gamma, p.phi, x.l, x.b,
                                _core.season_array(spec, x.S), _core.METHOD_CODE[method])


def _admissible_start(spec, y, p0, x0, method):
    """
    Point de départ admissible (choix d'implémentation, non prévu par le papier).

    Le départ du papier (alpha = beta = gamma = 0.5, phi = 0.9, X0 de la section 4.1)
    peut être hors domaine pour les modèles multiplicatifs :
      - l0 = ordonnée à l'origine d'une droite MCO sur 10 points peut être <= 0 pour
        une série à forte tendance (et b0 = 1 + b/a perd alors son sens) ;
      - sur des séries avec des pics aberrants, la récursion avec alpha = 0.5 fait
        passer mu_t, l_t ou s_t sous 0 en cours de route.
    L'optimiseur ne peut rien faire depuis un point où le critère vaut 1e12. Dans ce cas
    seulement, on essaie dans l'ordre :
      1. X0 de repli : l0 = moyenne de la 1re période désaisonnalisée, b0 = 0 (A, D) ou 1 (M),
         indices saisonniers heuristiques conservés ;
      2. paramètres lissés au minimum des bornes : alpha = beta = gamma = 0.1, phi = 0.98,
         avec le X0 heuristique puis le X0 de repli.
    Si aucun départ n'est admissible, le modèle est déclaré non estimable sur la série
    (il est alors exclu de la sélection, comme un modèle non admissible).
    Renvoie (p_start, x_start).
    """
    if _start_value(spec, y, p0, x0, method) < _core.BAD:
        return p0, x0
    k = spec.m if spec.has_season else min(3, len(y))
    z = y[:k]
    if spec.has_season:
        s_used = np.array([x0.S[spec.m - 1 - j] for j in range(k)])
        z = z - s_used if spec.seasonal == "A" else z / s_used
    b0 = {"N": 0.0, "A": 0.0, "D": 0.0, "M": 1.0}[spec.trend]
    x1 = ETSState(float(np.mean(z)), b0, None if x0.S is None else x0.S.copy())
    p1 = ETSParams(alpha=0.1, beta=0.1 if spec.has_trend else 0.0,
                   gamma=0.1 if spec.has_season else 0.0, phi=0.98 if spec.damped else 1.0)
    for p, x in ((p0, x1), (p1, x0), (p1, x1)):
        if _start_value(spec, y, p, x, method) < _core.BAD:
            return p, x
    return p0, x0


def _optimize(spec, y, method, packer: _Packer, p_start, x_start, optimizer, maxiter):
    # Critère évalué par le noyau compilé (_core.objective_core) : même valeur que
    # objective_value(ets_filter(...)) mais sans construire d'objets à chaque appel.
    y = np.ascontiguousarray(y, dtype=np.float64)
    err, trend, seas, m = _core.codes(spec)
    mcode = _core.METHOD_CODE[method]
    tf = packer.theta_fixed or ETSParams(alpha=0.5)
    theta_fixed = np.array([tf.alpha, tf.beta, tf.gamma, tf.phi], dtype=np.float64)
    xf = packer.x0_fixed or ETSState(0.0)
    S_fix = _core.season_array(spec, xf.S) if spec.has_season and xf.S is not None else _DUMMY_S
    scale = np.ascontiguousarray(packer.state_scale, dtype=np.float64)
    opt_theta, opt_states = bool(packer.opt_theta), bool(packer.opt_states)
    l_fix, b_fix = float(xf.l), float(xf.b)

    def f(z):
        return _core.objective_z(np.asarray(z, dtype=np.float64), y, err, trend, seas, m, mcode,
                                 opt_theta, opt_states, theta_fixed, l_fix, b_fix, S_fix, scale)

    z0 = packer.pack(p_start, x_start)
    res = minimize(f, z0, method=optimizer, bounds=packer.bounds(),
                   options={"maxiter": maxiter})
    # garde-fou : si l'optimiseur dégrade le point de départ, on garde le départ
    if res.fun > f(z0):
        return packer.unpack(z0), f(z0), res
    return packer.unpack(res.x), float(res.fun), res


# =============================================================================
# Résultat d'ajustement
# =============================================================================
@dataclass
class ETSFit:
    spec: ETSSpec
    params: ETSParams
    x0: ETSState
    y: np.ndarray
    method: str
    init: str
    objective: float
    lstar: float
    sigma2: float
    n_obs: int
    fit_time: float
    filter: object = field(repr=False)
    count_states_in_aic: bool = False

    # ------------------------------------------------------------ critères
    @property
    def n_aic_params(self) -> int:
        p = self.spec.n_params
        if self.count_states_in_aic:
            p += self.spec.n_free_states
        return p

    @property
    def aic(self) -> float:
        return self.lstar + 2 * self.n_aic_params

    @property
    def bic(self) -> float:
        return self.lstar + self.n_aic_params * np.log(self.n_obs)

    # ------------------------------------------------------------ sorties
    @property
    def fitted(self):
        """Prévisions à un pas mu_t sur l'échantillon d'apprentissage."""
        return self.filter.mu

    @property
    def residuals(self):
        """Innovations normalisées eps_t = e_t / k_t."""
        return self.filter.eps

    @property
    def final_state(self) -> ETSState:
        return self.filter.states[-1]

    def forecast(self, H: int):
        """Prévisions ponctuelles F_{n+1..n+H} (tableau 1)."""
        return forecast_from_state(self.spec, self.params, self.final_state, H)

    def simulate_future(self, H: int, n_paths: int = 5000, bootstrap: str = "parametric", rng=None):
        """Trajectoires futures simulées (section 4.2). bootstrap : 'parametric' ou 'residual'."""
        if bootstrap == "parametric":
            return simulate_paths(self.spec, self.params, self.final_state, H, n_paths,
                                  sigma=np.sqrt(self.sigma2), rng=rng)
        if bootstrap == "residual":
            return simulate_paths(self.spec, self.params, self.final_state, H, n_paths,
                                  residuals=self.residuals, rng=rng)
        raise ValueError("bootstrap doit valoir 'parametric' ou 'residual'")

    def prediction_intervals(self, H: int, level: float = 0.95, n_paths: int = 5000,
                             bootstrap: str = "parametric", rng=None):
        """Intervalles de prévision par quantiles empiriques des trajectoires simulées."""
        paths = self.simulate_future(H, n_paths, bootstrap, rng)
        a = (1 - level) / 2
        lo, hi = np.quantile(paths, [a, 1 - a], axis=0)
        return lo, hi

    def summary(self) -> dict:
        d = {"model": self.spec.name, "method": self.method, "init": self.init}
        d.update({n: getattr(self.params, n) for n in self.spec.param_names})
        d.update({"sigma2": self.sigma2, "L*": self.lstar, "AIC": self.aic, "BIC": self.bic,
                  "objective": self.objective, "time_s": self.fit_time})
        return d

    def __repr__(self):
        th = ", ".join(f"{n}={getattr(self.params, n):.3f}" for n in self.spec.param_names)
        return f"<ETSFit {self.spec.name} [{self.method}/{self.init}] {th} AIC={self.aic:.2f}>"


# =============================================================================
# Ajustement d'un modèle
# =============================================================================
def fit_ets(y, spec: ETSSpec, method: str = "amse", init: str = "full",
            optimizer: str = "L-BFGS-B", maxiter: int = 1000,
            count_states_in_aic: bool = False, start_params: ETSParams = None) -> ETSFit:
    """
    Ajuste un modèle ETS fixé à la série y.

    method : critère d'ajustement ('mle', 'mse', 'mape', 'amse', 'sigma')
    init   : 'heuristic', 'two_stage' ou 'full'
    count_states_in_aic : False = convention du papier (p = dim theta)
    start_params : point de départ des paramètres (défaut : celui du papier, alpha = beta =
                   gamma = 0.5, phi = 0.9). Sert à l'étude des optima locaux (notebook 04).
    """
    if method not in METHODS:
        raise ValueError(f"method doit être dans {METHODS}")
    if init not in INIT_STRATEGIES:
        raise ValueError(f"init doit être dans {INIT_STRATEGIES}")
    y = np.asarray(y, dtype=float)
    t0 = time.perf_counter()

    p0 = start_params if start_params is not None else initial_params(spec)
    x0 = _normalize_seasonal(spec, initial_states(y, spec))
    p0, x0 = _admissible_start(spec, y, p0, x0, method)

    if init == "heuristic":
        pk = _Packer(spec, y, x0, opt_theta=True, opt_states=False, x0_fixed=x0)
        (p, x), obj, _ = _optimize(spec, y, method, pk, p0, x0, optimizer, maxiter)
    elif init == "two_stage":
        pk1 = _Packer(spec, y, x0, opt_theta=True, opt_states=False, x0_fixed=x0)
        (p, _), _, _ = _optimize(spec, y, method, pk1, p0, x0, optimizer, maxiter)
        pk2 = _Packer(spec, y, x0, opt_theta=False, opt_states=True, theta_fixed=p)
        (p, x), obj, _ = _optimize(spec, y, method, pk2, p, x0, optimizer, maxiter)
    else:  # full
        pk = _Packer(spec, y, x0, opt_theta=True, opt_states=True)
        (p, x), obj, _ = _optimize(spec, y, method, pk, p0, x0, optimizer, maxiter)

    fr = ets_filter(spec, p, x, y)
    if not fr.valid:
        raise RuntimeError(f"{spec.name} : la récursion sort du domaine admissible")
    return ETSFit(spec=spec, params=p, x0=x, y=y, method=method, init=init, objective=obj,
                  lstar=lstar(fr), sigma2=float(np.mean(fr.eps ** 2)), n_obs=len(y),
                  fit_time=time.perf_counter() - t0, filter=fr,
                  count_states_in_aic=count_states_in_aic)
