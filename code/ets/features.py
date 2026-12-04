"""
Caractéristiques des séries (cours AST2) et sélection de modèle APPRISE (notebook 05, §5b).

Caractéristiques (calculées sur l'échantillon d'APPRENTISSAGE seulement) :
    longueur, cv, asymétrie, aplatissement, acf1, acf1 des différences, acf saisonnière,
    force de la tendance et de la saison (Wang, Smith & Hyndman 2006 :
    F_T = max(0, 1 - Var(R) / Var(T + R)), F_S = max(0, 1 - Var(R) / Var(S + R)) sur STL),
    entropie spectrale normalisée, linéarité (pente relative d'une régression linéaire),
    courbure (terme quadratique), statistique KPSS, part des variations positives, période m.

Méta-apprentissage (esprit FFORMS, Talagala, Hyndman & Athanasopoulos) :
    étiquette = meilleur modèle ETS a posteriori sur le test (parmi les K plus fréquents) ;
    forêt aléatoire entraînée en validation croisée par blocs de séries (5 plis) : la série
    évaluée n'est JAMAIS dans l'apprentissage du méta-modèle. Deux usages :
      - sélection : modèle de probabilité maximale ;
      - combinaison : moyenne des prévisions pondérée par les probabilités (esprit FFORMA).
"""
import warnings

import numpy as np
import pandas as pd

FEATURES = ["n", "m", "cv", "skew", "kurt", "acf1", "acf1_diff", "acf_seas", "trend_strength",
            "seas_strength", "spectral_entropy", "linearity", "curvature", "kpss", "frac_up"]


def _acf(x, k):
    x = np.asarray(x, float) - np.mean(x)
    d = np.dot(x, x)
    return float(np.dot(x[:-k], x[k:]) / d) if d > 0 and len(x) > k else 0.0


def series_features(y, m):
    from scipy.stats import kurtosis, skew
    y = np.asarray(y, float)
    n = len(y)
    f = {"n": n, "m": m, "cv": float(np.std(y) / abs(np.mean(y))) if np.mean(y) != 0 else np.nan,
         "skew": float(skew(y)), "kurt": float(kurtosis(y)), "acf1": _acf(y, 1),
         "acf1_diff": _acf(np.diff(y), 1) if n > 3 else 0.0,
         "acf_seas": _acf(y, m) if m > 1 else 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if m > 1 and n >= 2 * m + 1:
            from statsmodels.tsa.seasonal import STL
            r = STL(y, period=m, robust=True).fit()
            T, S, R = r.trend, r.seasonal, r.resid
        else:
            from statsmodels.nonparametric.smoothers_lowess import lowess
            T = lowess(y, np.arange(n), frac=min(1.0, max(0.3, 7 / n)), return_sorted=False)
            S, R = np.zeros(n), y - T
        vr = np.var(R)
        f["trend_strength"] = float(max(0.0, 1 - vr / np.var(T + R))) if np.var(T + R) > 0 else 0.0
        f["seas_strength"] = float(max(0.0, 1 - vr / np.var(S + R))) if m > 1 and np.var(S + R) > 0 else 0.0
        p = np.abs(np.fft.rfft(y - y.mean())[1:]) ** 2
        p = p / p.sum() if p.sum() > 0 else np.ones_like(p) / len(p)
        f["spectral_entropy"] = float(-np.sum(p * np.log(p + 1e-300)) / np.log(len(p))) if len(p) > 1 else 0.0
        t = np.arange(n) / n
        X = np.column_stack([np.ones(n), t, t ** 2])
        c = np.linalg.lstsq(X, (y - y.mean()) / (np.std(y) or 1.0), rcond=None)[0]
        f["linearity"], f["curvature"] = float(c[1]), float(c[2])
        try:
            from statsmodels.tsa.stattools import kpss
            f["kpss"] = float(kpss(y, regression="c", nlags="auto")[0])
        except Exception:
            f["kpss"] = np.nan
        f["frac_up"] = float(np.mean(np.diff(y) > 0)) if n > 1 else 0.5
    return f


def m3_feature_table(series):
    return pd.DataFrame([{"id": s.id, "category": s.category, **series_features(s.y_train, s.m)}
                         for s in series])


def meta_learning(R, F, top_k=8, n_splits=5, seed=0, n_estimators=300):
    """
    R : résultats M3 (load_m3_results) ; F : table des caractéristiques (m3_feature_table).
    Renvoie un DataFrame par série : sMAPE de la sélection AIC, de la sélection apprise, de la
    combinaison apprise, de l'oracle (restreint aux modèles candidats) et l'importance des variables.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    from .limits import _smape
    Rd = {r["id"]: r for r in R}
    F = F[F["id"].isin(Rd)].reset_index(drop=True)
    err = []
    for sid in F["id"]:
        r = Rd[sid]
        err.append({k: float(np.mean(_smape(r["y_test"], v["forecast"]))) for k, v in r["models"].items()})
    E = pd.DataFrame(err)
    best = E.idxmin(axis=1)
    top = best.value_counts().index[:top_k].tolist()
    lab = best.where(best.isin(top), other=E[top].idxmin(axis=1))
    X = F[FEATURES].fillna(0.0).to_numpy()
    y = lab.to_numpy()
    proba = np.zeros((len(F), len(top)))
    imp = np.zeros(len(FEATURES))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=3, random_state=seed,
                                     n_jobs=1, class_weight="balanced_subsample").fit(X[tr], y[tr])
        P = clf.predict_proba(X[te])
        for j, c in enumerate(clf.classes_):
            proba[te, top.index(c)] = P[:, j]
        imp += clf.feature_importances_ / n_splits
    rows = []
    for i, sid in enumerate(F["id"]):
        r = Rd[sid]
        av = [c for c in top if c in r["models"]]
        pr = np.array([proba[i, top.index(c)] for c in av])
        sel = av[int(np.argmax(pr))] if len(av) else r["best"]
        if pr.sum() > 0:
            comb = (pr / pr.sum()) @ np.array([r["models"][c]["forecast"] for c in av])
        else:
            comb = np.asarray(r["models"][r["best"]]["forecast"])
        rows.append({"id": sid, "category": r["category"],
                     "AIC (papier)": E.loc[i, r["best"]],
                     "sélection apprise": E.loc[i, sel] if sel in E.columns else np.nan,
                     "combinaison apprise": float(np.mean(_smape(r["y_test"], comb))),
                     "oracle (K modèles)": float(E.loc[i, av].min()) if av else np.nan,
                     "oracle (tous)": float(E.loc[i].min()), "label": y[i], "pred": sel})
    return pd.DataFrame(rows), pd.Series(imp, index=FEATURES).sort_values(ascending=False), top
