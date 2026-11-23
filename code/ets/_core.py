"""
Noyau compilé (numba) des récursions ETS : mêmes équations que recursions.py (tableau 2
du papier), réécrites sans objets Python pour être appelées des milliers de fois par
l'optimiseur.

Pourquoi numba et pas le GPU : la récursion est séquentielle en t (x_t dépend de x_{t-1})
et chaque série est courte (n <= 126 dans M3). Le coût vient de l'interpréteur Python,
pas du calcul : compiler la boucle donne un facteur ~100, alors qu'un GPU n'accélère ni
l'optimiseur scipy ni une boucle de 126 pas. Le parallélisme utile est entre séries
(joblib, un processus par cœur CPU).

Codes entiers :
    err   : 0 = A, 1 = M
    trend : 0 = N, 1 = A, 2 = M, 3 = D
    seas  : 0 = N, 1 = A, 2 = M
    method: 0 = mle, 1 = mse, 2 = mape, 3 = amse, 4 = sigma

État saisonnier : S[0] = s_t (le plus récent), ..., S[m-1] = s_{t-m+1}
(même convention que recursions.py). Sans saison, S est un tableau factice de longueur 1.

Le fichier recursions.py garde l'implémentation Python de référence ; les tests
vérifient que les deux donnent les mêmes résultats.
"""
import numpy as np
from numba import njit

ERR_CODE = {"A": 0, "M": 1}
TREND_CODE = {"N": 0, "A": 1, "M": 2, "D": 3}
SEAS_CODE = {"N": 0, "A": 1, "M": 2}
METHOD_CODE = {"mle": 0, "mse": 1, "mape": 2, "amse": 3, "sigma": 4}

BAD = 1e12  # valeur renvoyée hors du domaine admissible


@njit(cache=True)
def forecast_core(trend, seas, m, phi, l, b, S, H, out):
    """Prévisions F_{t+1..t+H} depuis l'état (l, b, S) : tableau 1. Écrit dans out."""
    for h in range(1, H + 1):
        if trend == 0:
            tp = l
        elif trend == 1:
            tp = l + h * b
        elif trend == 2:
            tp = l * b ** h
        else:
            if phi == 1.0:
                damp = float(h)
            else:
                damp = (1.0 - phi ** h) / (1.0 - phi)
            tp = l + damp * b
        if seas == 0:
            out[h - 1] = tp
        else:
            s = S[m - 1 - ((h - 1) % m)]
            if seas == 1:
                out[h - 1] = tp + s
            else:
                out[h - 1] = tp * s


@njit(cache=True)
def update_core(trend, seas, m, alpha, beta, gamma, phi, l, b, S, e):
    """
    x_t = f(x_{t-1}) + g(x_{t-1}) eps_t écrit avec e_t = y_t - mu_t (tableau 2).
    Renvoie (l_t, b_t) et met à jour S en place.
    """
    if trend == 0:
        q = l
    elif trend == 2:
        q = l * b
    else:
        q = l + b
    s_old = S[m - 1] if seas > 0 else 0.0
    s_div = s_old if seas == 2 else 1.0

    l_new = q + alpha * e / s_div
    if trend == 0:
        b_new = 0.0
    elif trend == 1:
        b_new = b + alpha * beta * e / s_div
    elif trend == 3:
        b_new = phi * b + alpha * beta * e / s_div
    else:
        b_new = b + alpha * beta * e / (s_div * l)

    if seas > 0:
        if seas == 1:
            s_new = s_old + gamma * e
        else:
            s_new = s_old + gamma * e / q
        for i in range(m - 1, 0, -1):
            S[i] = S[i - 1]
        S[0] = s_new
    return l_new, b_new


@njit(cache=True)
def state_ok(err, trend, seas, m, l, b, S, mu):
    """Contrôles de domaine (même règle que recursions._state_is_valid)."""
    if not (np.isfinite(mu) and np.isfinite(l) and np.isfinite(b)):
        return False
    if err == 1 and mu <= 0.0:
        return False
    if trend == 2 and (l <= 0.0 or b <= 0.0):
        return False
    if seas == 2:
        for i in range(m):
            if S[i] <= 0.0:
                return False
    return True


@njit(cache=True)
def filter_core(y, err, trend, seas, m, alpha, beta, gamma, phi, l0, b0, S0, Hm):
    """
    Passage complet sur y. Renvoie (mu, e, multi, valid, L, B, SS) où L, B, SS sont
    les historiques d'états x_0..x_n (lignes après arrêt = NaN si invalide).
    multi[t, h-1] = erreur de prévision à h pas depuis l'origine t-1 (si Hm > 0).
    """
    n = y.shape[0]
    mS = S0.shape[0]
    mu = np.full(n, np.nan)
    e = np.full(n, np.nan)
    Hc = Hm if Hm > 0 else 1
    multi = np.full((n, Hc), np.nan)
    L = np.full(n + 1, np.nan)
    B = np.full(n + 1, np.nan)
    SS = np.full((n + 1, mS), np.nan)
    f = np.empty(Hc)
    S = S0.copy()
    l = l0
    b = b0
    L[0] = l; B[0] = b; SS[0, :] = S
    valid = True
    for t in range(n):
        forecast_core(trend, seas, m, phi, l, b, S, Hc, f)
        mut = f[0]
        if not state_ok(err, trend, seas, m, l, b, S, mut):
            valid = False
            break
        if Hm > 0:
            hmax = min(Hm, n - t)
            for h in range(hmax):
                multi[t, h] = y[t + h] - f[h]
        mu[t] = mut
        et = y[t] - mut
        e[t] = et
        l, b = update_core(trend, seas, m, alpha, beta, gamma, phi, l, b, S, et)
        L[t + 1] = l; B[t + 1] = b; SS[t + 1, :] = S
    return mu, e, multi, valid, L, B, SS


@njit(cache=True)
def objective_core(y, err, trend, seas, m, alpha, beta, gamma, phi, l0, b0, S0, method):
    """
    Valeur du critère d'estimation sans rien stocker (appelé par l'optimiseur).
    method : 0 mle (L*, éq. 9), 1 mse, 2 mape, 3 amse (MSE_1..3), 4 sigma.
    """
    n = y.shape[0]
    Hm = 3 if method == 3 else 1
    f = np.empty(Hm)
    S = S0.copy()
    l = l0
    b = b0
    sum_e2 = 0.0
    sum_eps2 = 0.0
    sum_logk = 0.0
    sum_ape = 0.0
    sse_h = np.zeros(3)
    cnt_h = np.zeros(3)
    for t in range(n):
        forecast_core(trend, seas, m, phi, l, b, S, Hm, f)
        mut = f[0]
        if not state_ok(err, trend, seas, m, l, b, S, mut):
            return BAD
        et = y[t] - mut
        k = 1.0 if err == 0 else mut
        sum_e2 += et * et
        eps = et / k
        sum_eps2 += eps * eps
        sum_logk += np.log(abs(k))
        if method == 2:                     # MAPE seulement (y = 0 -> critère infini)
            sum_ape += abs(et / y[t]) if y[t] != 0.0 else BAD
        if method == 3:
            hmax = min(3, n - t)
            for h in range(hmax):
                d = y[t + h] - f[h]
                sse_h[h] += d * d
                cnt_h[h] += 1.0
        l, b = update_core(trend, seas, m, alpha, beta, gamma, phi, l, b, S, et)

    if method == 0:
        if sum_eps2 <= 0.0:
            return BAD
        val = n * np.log(sum_eps2) + 2.0 * sum_logk
    elif method == 1:
        val = sum_e2 / n
    elif method == 2:
        val = 100.0 * sum_ape / n
    elif method == 3:
        acc = 0.0
        nh = 0
        for h in range(3):
            if cnt_h[h] > 0:
                acc += sse_h[h] / cnt_h[h]
                nh += 1
        val = acc / nh
    else:
        val = sum_eps2 / n
    if not np.isfinite(val):
        return BAD
    return val


@njit(cache=True)
def simulate_paths_core(err, trend, seas, m, alpha, beta, gamma, phi, l0, b0, S0, draws):
    """
    Trajectoires futures : y = mu + k eps, avec eps = draws[i, t] (section 4.2).
    Renvoie (paths, invalid) ; invalid[i] = True si la trajectoire i sort du domaine
    (mu <= 0 en erreur M, l ou b <= 0 en tendance M, s <= 0 en saison M, non fini)
    à un instant quelconque. La simulation continue quand même (fidèle au papier).
    """
    P, H = draws.shape
    out = np.empty((P, H))
    invalid = np.zeros(P, dtype=np.bool_)
    f = np.empty(1)
    S = np.empty_like(S0)
    for i in range(P):
        l = l0
        b = b0
        S[:] = S0
        for t in range(H):
            forecast_core(trend, seas, m, phi, l, b, S, 1, f)
            mut = f[0]
            if not state_ok(err, trend, seas, m, l, b, S, mut):
                invalid[i] = True
            k = 1.0 if err == 0 else mut
            et = k * draws[i, t]
            out[i, t] = mut + et
            l, b = update_core(trend, seas, m, alpha, beta, gamma, phi, l, b, S, et)
    return out, invalid


def codes(spec):
    """ETSSpec -> (err, trend, seas, m) entiers pour le noyau."""
    return (ERR_CODE[spec.error], TREND_CODE[spec.trend], SEAS_CODE[spec.seasonal],
            spec.m if spec.has_season else 1)


def season_array(spec, S):
    """Tableau saisonnier pour le noyau (factice de longueur 1 sans saison)."""
    if spec.has_season:
        return np.ascontiguousarray(S, dtype=np.float64)
    return np.zeros(1)


@njit(cache=True)
def objective_z(z, y, err, trend, seas, m, method, opt_theta, opt_states, theta_fixed,
                l_fix, b_fix, S_fix, scale):
    """
    Critère en fonction du vecteur optimisé z (même codage que estimation._Packer) :
        z = [alpha, (beta), (gamma), (u)] puis [l0, (b0), (s_0..s_{-m+2})] / scale
    avec phi = beta + u (1 - beta) et le dernier indice saisonnier déduit de la
    normalisation (somme 0 ou m). Évite de construire des objets Python à chaque appel.
    """
    i = 0
    if opt_theta:
        alpha = z[0]
        i = 1
        beta = 0.0
        gamma = 0.0
        phi = 1.0
        if trend > 0:
            beta = z[i]
            i += 1
        if seas > 0:
            gamma = z[i]
            i += 1
        if trend == 3:
            phi = beta + z[i] * (1.0 - beta)
            i += 1
    else:
        alpha = theta_fixed[0]
        beta = theta_fixed[1]
        gamma = theta_fixed[2]
        phi = theta_fixed[3]
    if opt_states:
        j = 0
        l0 = z[i] * scale[0]
        j = 1
        b0 = 0.0
        if trend > 0:
            b0 = z[i + 1] * scale[1]
            j = 2
        if seas > 0:
            S0 = np.empty(m)
            acc = 0.0
            for k in range(m - 1):
                S0[k] = z[i + j + k] * scale[j + k]
                acc += S0[k]
            S0[m - 1] = -acc if seas == 1 else m - acc
        else:
            S0 = np.zeros(1)
    else:
        l0 = l_fix
        b0 = b_fix
        S0 = S_fix
    return objective_core(y, err, trend, seas, m, alpha, beta, gamma, phi, l0, b0, S0, method)
