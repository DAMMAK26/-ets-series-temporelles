"""
Détection de ruptures et d'anomalies fondée sur l'ETS (notebooks 06 et 07), comparée aux
méthodes du cours AST5 (PELT et coûts L2 / rbf, Med-Mad, matrix profile) et AST4.

Innovations normalisées : z_t = e_t / sigma_hat (erreur A) ou e_t / (mu_t sigma_hat) (erreur M).
Sous le modèle, z_t ~ iid N(0, 1) : toute rupture du processus générateur se lit comme une
rupture de la loi de z_t (moyenne si saut de niveau, dérive si rupture de pente, variance...).

En ligne
    cusum       CUSUM bilatéral de Page (1954) : S+_t = max(0, S+_{t-1} + z_t - k), alarme si > h.
                k = 0.5, h = 5 : délai moyen ~ 10 pas pour un saut de 1 sigma, ARL0 ~ 465.
    bocpd       Détection bayésienne en ligne (Adams & MacKay 2007), modèle gaussien de moyenne et
                variance inconnues (a priori Normal-Gamma), hasard constant 1/lambda.
Hors ligne
    pelt_*      ruptures.Pelt (Killick et al. 2012) avec le coût L2, rbf, ou CostETS :
                c(y[a:b]) = (b - a) log sigma_hat^2_ETS(y[a:b]) = -2 log-vraisemblance gaussienne
                (à constante près) d'un ETS ajusté sur le segment  =>  « ETS par morceaux ».
Anomalies
    ets_scores  |z_t| avec filtre ROBUSTE : si |z_t| > k, l'état n'est pas mis à jour avec e_t mais
                avec e_t tronqué à k sigma (Huber) — sinon l'anomalie contamine les prévisions
                suivantes (effet de masquage, cf. Gelper, Fried & Croux 2010).
    med_mad     score glissant |y - médiane| / (1.4826 MAD) (cours AST5, « Med-Mad »)
    stl_iqr     résidu STL hors de [Q1 - 3 IQR, Q3 + 3 IQR]
    matrix_profile  distance de chaque sous-séquence z-normalisée à sa plus proche voisine
                (Yeh et al. 2016) : les anomalies de FORME ont un profil élevé.
"""
import numpy as np

from .estimation import fit_ets
from .recursions import one_step_mean, update_state
from .spec import parse_spec


# =============================================================================
# Innovations normalisées en ligne (filtre robuste optionnel)
# =============================================================================
def online_innovations(y, fit, start, k_robust=None, lam_var=None):
    """
    Filtre l'ETS ajusté `fit` à partir de l'état après y[:start] et renvoie z_t (t >= start),
    mu_t et un booléen « point tronqué ». k_robust : seuil de Huber (None = filtre classique).
    lam_var : si donné, sigma suivi par EWMA ; sinon sigma de l'ajustement.
    """
    from .recursions import ets_filter
    spec, p = fit.spec, fit.params
    fr = ets_filter(spec, p, fit.x0, np.asarray(y[:start], float))
    st = fr.states[-1]
    s2 = float(fit.sigma2)
    T = len(y)
    Z, MU, CL = np.full(T, np.nan), np.full(T, np.nan), np.zeros(T, bool)
    for t in range(start, T):
        mu = one_step_mean(spec, p, st)
        scale = np.sqrt(s2) * (abs(mu) if spec.error == "M" else 1.0)
        e = y[t] - mu
        z = e / scale
        Z[t], MU[t] = z, mu
        if k_robust is not None and abs(z) > k_robust:
            e = np.sign(e) * k_robust * scale
            CL[t] = True
        st = update_state(spec, p, st, e)
        if lam_var is not None and not CL[t]:
            s2 = lam_var * s2 + (1 - lam_var) * (z * np.sqrt(s2)) ** 2
    return Z, MU, CL


# =============================================================================
# En ligne : CUSUM et BOCPD
# =============================================================================
def cusum(z, k=0.5, h=5.0, reset=True):
    """Alarmes (indices) et statistiques S+ / S- ; après une alarme, remise à zéro."""
    sp = sm = 0.0
    alarms, SP, SM, last_zero = [], np.zeros(len(z)), np.zeros(len(z)), []
    lz = 0
    for t, v in enumerate(z):
        if not np.isfinite(v):
            continue
        sp = max(0.0, sp + v - k)
        sm = max(0.0, sm - v - k)
        if sp == 0 and sm == 0:
            lz = t
        SP[t], SM[t] = sp, sm
        if sp > h or sm > h:
            alarms.append(t)
            last_zero.append(lz)
            if reset:
                sp = sm = 0.0
                lz = t
    return {"alarms": np.array(alarms, int), "start_estimates": np.array(last_zero, int), "S+": SP, "S-": SM}


def bocpd(x, hazard=1 / 200, mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0, rmax=400, threshold=0.5,
          min_gap=10):
    """
    Adams & MacKay (2007). Loi a posteriori de la longueur de run r_t ; prédictive de Student.
    Alarme quand P(r_t < 5 | x_{1:t}) dépasse `threshold` (au plus une alarme par `min_gap` pas).
    Renvoie alarmes, MAP de r_t et matrice (tronquée) des probabilités de run pour la figure.
    """
    x = np.asarray(x, float)
    T = len(x)
    logR = np.array([0.0])
    mu, ka, al, be = (np.array([v]) for v in (mu0, kappa0, alpha0, beta0))
    RL = np.zeros((min(rmax, T) + 1, T))
    rmap, alarms, last = np.zeros(T, int), [], -min_gap
    lh, l1h = np.log(hazard), np.log(1 - hazard)
    from scipy.special import gammaln
    for t in range(T):
        xt = x[t]
        if not np.isfinite(xt):
            continue
        df = 2 * al
        scale2 = be * (ka + 1) / (al * ka)
        lp = (gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(np.pi * df * scale2)
              - (df + 1) / 2 * np.log1p((xt - mu) ** 2 / (df * scale2)))
        growth = logR + lp + l1h
        cp = np.logaddexp.reduce(logR + lp + lh)
        logR = np.r_[cp, growth]
        logR -= np.logaddexp.reduce(logR)
        mu_n = (ka * mu + xt) / (ka + 1)
        be_n = be + ka * (xt - mu) ** 2 / (2 * (ka + 1))
        mu = np.r_[mu0, mu_n]
        ka = np.r_[kappa0, ka + 1]
        al = np.r_[alpha0, al + 0.5]
        be = np.r_[beta0, be_n]
        if len(logR) > rmax:
            logR, mu, ka, al, be = logR[:rmax], mu[:rmax], ka[:rmax], al[:rmax], be[:rmax]
            logR -= np.logaddexp.reduce(logR)
        R = np.exp(logR)
        RL[:len(R), t] = R[:RL.shape[0]]
        rmap[t] = int(np.argmax(R))
        if t > 10 and R[:5].sum() > threshold and t - last >= min_gap:
            alarms.append(t)
            last = t
    return {"alarms": np.array(alarms, int), "rmap": rmap, "RL": RL}


# =============================================================================
# Hors ligne : PELT avec coûts du cours et coût ETS
# =============================================================================
def _cost_ets_class():
    from ruptures.base import BaseCost

    class CostETS(BaseCost):
        """c(y[a:b]) = n log(sigma^2) d'un ETS (A,N,N par défaut) ajusté par MV sur le segment."""
        model = "ets"
        min_size = 12

        def __init__(self, spec_name="A,N,N"):
            self.spec = parse_spec(spec_name)
            self.cache = {}

        def fit(self, signal):
            self.signal = np.asarray(signal, float).ravel()
            self.var0 = float(np.var(np.diff(self.signal))) or 1.0
            return self

        def error(self, start, end):
            key = (start, end)
            if key not in self.cache:
                seg = self.signal[start:end]
                try:
                    f = fit_ets(seg, self.spec, method="mle", init="heuristic")
                    s2 = max(float(f.sigma2), 1e-6 * self.var0)
                except Exception:
                    s2 = float(np.var(seg)) + 1e-6 * self.var0
                self.cache[key] = len(seg) * np.log(s2)
            return self.cache[key]

    return CostETS


def pelt(signal, cost="l2", pen=None, min_size=12, jump=4, spec_name="A,N,N"):
    """Ruptures par PELT. pen = None : pénalité BIC-like 2 log(n) * dim (Killick et al.)."""
    import ruptures as rpt
    x = np.asarray(signal, float)
    n = len(x)
    if cost == "ets":
        algo = rpt.Pelt(custom_cost=_cost_ets_class()(spec_name), min_size=min_size, jump=jump)
        p = pen if pen is not None else 3 * np.log(n)       # 2 paramètres + 1 rupture
    else:
        algo = rpt.Pelt(model=cost, min_size=min_size, jump=jump)
        if pen is None:
            s2 = np.var(np.diff(x)) / 2                        # variance du bruit (différences)
            p = 2 * s2 * np.log(n) if cost == "l2" else 2 * np.log(n)
        else:
            p = pen
    bk = algo.fit(x.reshape(-1, 1)).predict(pen=p)
    return [b for b in bk if b < n]


# =============================================================================
# Anomalies
# =============================================================================
def med_mad_scores(y, window=12):
    y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    for t in range(window, len(y)):
        w = y[t - window:t]
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med)) or 1e-9
        out[t] = abs(y[t] - med) / mad
    return out


def stl_scores(y, m):
    from statsmodels.tsa.seasonal import STL
    y = np.asarray(y, float)
    r = STL(y, period=max(m, 2), robust=True).fit().resid
    q1, q3 = np.quantile(r, [0.25, 0.75])
    iqr = q3 - q1 or 1e-9
    return np.maximum(q1 - r, r - q3) / iqr


def matrix_profile(y, L):
    """Profil de matrice exact (z-normalisation, zone d'exclusion L/2), O(n^2), n <= quelques milliers."""
    y = np.asarray(y, float)
    n = len(y) - L + 1
    S = np.lib.stride_tricks.sliding_window_view(y, L)
    mu, sd = S.mean(1, keepdims=True), S.std(1, keepdims=True)
    sd[sd == 0] = 1e-9
    Z = (S - mu) / sd
    G = Z @ Z.T
    D = np.sqrt(np.maximum(2 * L * (1 - G / L), 0))
    for i in range(n):
        D[i, max(0, i - L // 2):i + L // 2 + 1] = np.inf
    mp = D.min(1)
    out = np.full(len(y), np.nan)
    # score d'un point = max des profils des sous-séquences qui le contiennent
    for i in range(n):
        out[i:i + L] = np.fmax(out[i:i + L], mp[i])
    return out


# =============================================================================
# Métriques d'évaluation (cours AST5 : ponctuel ou par plages)
# =============================================================================
def match_events(true, pred, margin):
    """Appariement glouton à ±margin : (vrais positifs, précision, rappel, F1, délais)."""
    true, pred = sorted(int(t) for t in true), sorted(int(p) for p in pred)
    used, tp, delays = set(), 0, []
    for t in true:
        cand = [p for p in pred if p not in used and abs(p - t) <= margin]
        if cand:
            p = min(cand, key=lambda q: abs(q - t))
            used.add(p)
            tp += 1
            delays.append(p - t)
    prec = tp / len(pred) if pred else (1.0 if not true else 0.0)
    rec = tp / len(true) if true else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"tp": tp, "precision": prec, "recall": rec, "f1": f1, "delays": delays,
            "n_pred": len(pred), "n_true": len(true)}


def detection_delay(alarms, t0):
    after = [a for a in alarms if a >= t0]
    return (after[0] - t0) if after else np.nan


def best_f1_threshold(scores, labels):
    """F1 maximal sur les seuils (borne optimiste, pour comparer des SCORES entre méthodes) et AUC-PR."""
    from sklearn.metrics import average_precision_score, precision_recall_curve
    ok = np.isfinite(scores)
    s, l = scores[ok], labels[ok].astype(int)
    if l.sum() == 0:
        return np.nan, np.nan
    p, r, _ = precision_recall_curve(l, s)
    f = np.max(2 * p * r / np.maximum(p + r, 1e-12))
    return float(f), float(average_precision_score(l, s))
