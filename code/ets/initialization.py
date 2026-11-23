"""
Initialisation heuristique des états X0 = (l0, b0, s0, ..., s_{-m+1}) : section 4.1 du papier.

Valeurs de départ des paramètres : alpha = beta = gamma = 0.5, phi = 0.9.

États initiaux :
  1. Données saisonnières : moyenne mobile 2 x m sur les premières années (jusqu'à 4 ans) -> f_t,
     définie pour t = m/2 + 1, m/2 + 2, ...
  2. Saison additive : données détrendées y_t - f_t ; multiplicative : y_t / f_t.
     Indices initiaux s_{-m+1}, ..., s_0 = moyenne des données détrendées pour chaque saison
     sur les 3 premières années disponibles (de t = m/2 + 1 à t = 7m/2), puis normalisation
     (somme 0 en additif, somme m en multiplicatif).
  3. Tendance linéaire par MCO sur les 10 premières valeurs désaisonnalisées
     (ou les 10 premières observations si pas de saison) contre t = 1, ..., 10.
  4. l0 = ordonnée à l'origine a ; b0 = pente b (tendance A ou D) ; b0 = 1 + b/a (tendance M).

Ces valeurs servent de point de départ ; selon la stratégie, elles sont ensuite raffinées
par l'optimisation (voir estimation.py).

Remarques d'implémentation (non précisées par le papier) :
  - m impair : on utilise une moyenne mobile simple d'ordre m (centrée) au lieu du 2 x m.
  - séries courtes : on utilise ce qui est disponible (au moins une saison complète
    détrendée par position) ; on réduit la fenêtre de régression à n si n < 10.
"""
import numpy as np

from .recursions import ETSParams, ETSState
from .spec import ETSSpec

DEFAULT_THETA = {"alpha": 0.5, "beta": 0.5, "gamma": 0.5, "phi": 0.9}


def initial_params(spec: ETSSpec) -> ETSParams:
    d = {k: DEFAULT_THETA[k] for k in spec.param_names}
    return ETSParams(alpha=d["alpha"], beta=d.get("beta", 0.0),
                     gamma=d.get("gamma", 0.0), phi=d.get("phi", 1.0))


def centered_moving_average(y, m):
    """
    Moyenne mobile centrée 2 x m (m pair) ou m (m impair).
    Retourne un tableau de même longueur que y, NaN là où elle n'est pas définie.
    Pour m pair, avec indices 1-based, f_t est défini pour t = m/2 + 1, ..., n - m/2.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    f = np.full(n, np.nan)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
        half = m // 2
    else:
        w = np.ones(m) / m
        half = m // 2
    for i in range(half, n - half):
        f[i] = np.dot(w, y[i - half:i + half + 1])
    return f


def initial_seasonal_indices(y, spec: ETSSpec):
    """
    Indices saisonniers initiaux, rangés pour l'état : S[0] = s_0, S[1] = s_{-1}, ..., S[m-1] = s_{-m+1}.
    """
    m = spec.m
    y = np.asarray(y, dtype=float)
    y_ma = y[: min(len(y), 4 * m)]                 # jusqu'à 4 années pour la moyenne mobile
    f = centered_moving_average(y_ma, m)

    if spec.seasonal == "A":
        detr = y_ma - f
    else:
        detr = y_ma / f

    # 3 premières années disponibles : de t = m/2 + 1 à t = 7m/2 (1-based) -> indices m/2 .. 7m/2 - 1
    start = m // 2
    stop = min(len(detr), (7 * m) // 2)
    idx_by_pos = np.full(m, np.nan)               # idx_by_pos[j] = indice de la saison de l'instant j+1
    for j in range(m):
        positions = np.arange(j, stop, m)
        positions = positions[positions >= start]
        vals = detr[positions]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            idx_by_pos[j] = vals.mean()
    if np.any(~np.isfinite(idx_by_pos)):
        raise ValueError("série trop courte pour initialiser la saisonnalité "
                         f"(au moins ~ 2 périodes nécessaires, n = {len(y)}, m = {m})")

    # normalisation
    if spec.seasonal == "A":
        idx_by_pos = idx_by_pos - idx_by_pos.mean()          # somme = 0
    else:
        idx_by_pos = idx_by_pos * m / idx_by_pos.sum()       # somme = m

    # L'instant t = j+1 (j = 0..m-1) utilise s_{t-m} = s_{j+1-m}.
    # Dans l'état : S[i] = s_{-i}  <=>  j + 1 - m = -i  <=>  j = m - 1 - i
    S = idx_by_pos[::-1].copy()
    return S


def initial_states(y, spec: ETSSpec) -> ETSState:
    """X0 heuristique de la section 4.1."""
    y = np.asarray(y, dtype=float)
    S = None
    if spec.has_season:
        S = initial_seasonal_indices(y, spec)
        # désaisonnalisation : l'instant t = j+1 utilise S[m-1-(j % m)]
        n_adj = min(10, len(y))
        s_used = np.array([S[spec.m - 1 - (j % spec.m)] for j in range(n_adj)])
        z = y[:n_adj] - s_used if spec.seasonal == "A" else y[:n_adj] / s_used
    else:
        z = y[: min(10, len(y))]

    t = np.arange(1, len(z) + 1, dtype=float)
    if len(z) >= 2:
        slope, intercept = np.polyfit(t, z, 1)
    else:
        slope, intercept = 0.0, float(z[0])

    l0 = intercept
    b0 = 0.0
    if spec.trend in ("A", "D"):
        b0 = slope
    elif spec.trend == "M":
        b0 = 1.0 + slope / intercept
    return ETSState(l0, b0, S)
