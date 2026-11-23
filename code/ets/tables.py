"""
Construction des tableaux à partir des résultats de experiments.run_m3.

Conventions (celles de M3 et du papier) :
    sMAPE_h = moyenne sur les séries de 200 |y - F| / (y + F), pour l'horizon h ;
    moyenne « 1-k » = moyenne des sMAPE_h pour h = 1..k (séries ayant cet horizon).

Sous-ensembles « seasonal / nonseasonal » (tableaux 10 et 11) : le papier reprend le
découpage des organisateurs de M3 (862 / 2141 séries), dont la règle n'est pas
publiée. Nous utilisons le test ACF à 90 % de M3 sur l'échantillon d'apprentissage
(séries trimestrielles et mensuelles qui le passent), ce qui donne 1330 / 1673 séries :
la comparaison de ces deux tableaux n'est donc qu'indicative.

Prévisions bornées à 0 (CLIP_NONNEG = True) : toutes les séries M3 sont strictement
positives, mais une tendance additive peut faire passer la prévision sous 0. Le sMAPE
explose alors (dénominateur y + F proche de 0) : une seule série mensuelle (N2752,
ETS(M,A,M), sMAPE 21 960 %) ajoutait +15 points à la moyenne mensuelle. Comme le
font les implémentations usuelles pour des données positives, on borne la prévision
à 0, ce qui borne le sMAPE à 200 %. Mettre CLIP_NONNEG = False pour les chiffres bruts.
"""
from collections import Counter

import numpy as np
import pandas as pd

from .paper_tables import M3_TABLES


CLIP_NONNEG = True


def smape_vec(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return 200.0 * np.abs(y - f) / (y + f)


def _clip(f):
    return np.maximum(np.asarray(f, float), 0.0) if CLIP_NONNEG else f


def forecast_of(r, selector="aic"):
    """Prévision retenue pour la série r selon le sélecteur (bornée à 0 si CLIP_NONNEG)."""
    if selector == "naive2":
        return r["naive2"]
    models = r["models"]
    if selector in ("aic", "bic"):
        name = min(models, key=lambda k: models[k][selector])
    elif selector == "oracle":            # meilleur modèle a posteriori (non utilisable en pratique)
        name = min(models, key=lambda k: np.mean(smape_vec(r["y_test"], _clip(models[k]["forecast"]))))
    elif selector in models:
        name = selector
    else:
        return None
    return _clip(models[name]["forecast"])


def subset(results, name):
    ok = [r for r in results if "error" not in r]
    if name == "all":
        return ok
    if name == "seasonal":
        return [r for r in ok if r["m"] > 1 and r["seasonal_test"]]
    if name == "nonseasonal":
        return [r for r in ok if not (r["m"] > 1 and r["seasonal_test"])]
    return [r for r in ok if r["category"] == name]


def horizon_errors(results, selector="aic"):
    """Dictionnaire h -> liste des sMAPE à l'horizon h (une valeur par série)."""
    E = {}
    for r in results:
        f = forecast_of(r, selector)
        if f is None:
            continue
        for h, e in enumerate(smape_vec(r["y_test"], f), start=1):
            E.setdefault(h, []).append(e)
    return E


def smape_row(results, columns, selector="aic"):
    E = horizon_errors(results, selector)
    means = {h: float(np.mean(v)) for h, v in E.items()}
    row = {}
    for c in columns:
        if isinstance(c, str):                       # "1-k"
            k = int(c.split("-")[1])
            row[c] = float(np.mean([means[h] for h in range(1, k + 1) if h in means]))
        else:
            row[c] = means.get(c, np.nan)
    return row


def m3_table(results, name, selectors=("aic",), labels=None, with_paper=True):
    """
    Tableau du papier (9 à 15) + nos lignes. name : all, seasonal, nonseasonal, yearly,
    quarterly, monthly, other. selectors : 'aic' (algorithme du papier), 'bic',
    'oracle', 'naive2' (contrôle) ou un nom de modèle 'ETS(A,N,N)'.
    """
    num, paper = M3_TABLES[name]
    cols = list(paper.columns)
    rs = subset(results, name)
    labels = labels or {"aic": "Ours: AIC (papier)", "bic": "Ours: BIC", "oracle": "Ours: oracle",
                        "naive2": "Ours: Naive2"}
    rows = {labels.get(s, f"Ours: {s}"): smape_row(rs, cols, s) for s in selectors}
    ours = pd.DataFrame(rows).T[cols]
    out = pd.concat([paper, ours]) if with_paper else ours
    out.attrs["title"] = f"Tableau {num} -- {name} ({len(rs)} séries)"
    return out


def coverage_table(results, groups=("yearly", "quarterly", "monthly", "other", "all")):
    """Couverture (%) des intervalles à 95 % du modèle AIC (tableaux 3 et 5) + sorties de domaine."""
    rows = {}
    for g in groups:
        rs = [r for r in subset(results, g) if "ppi" in r]
        row = {}
        for key in ("ppi", "nppi"):
            inside = np.concatenate([(r["y_test"] >= r[key][0]) & (r["y_test"] <= r[key][1])
                                     for r in rs])
            row[key.upper() + " (%)"] = 100 * inside.mean()
        row["trajectoires hors domaine (%)"] = 100 * np.mean([r["ppi_invalid"] for r in rs])
        row["séries"] = len(rs)
        rows[g] = row
    return pd.DataFrame(rows).T


def coverage_by_horizon(results, key="ppi"):
    rs = [r for r in subset(results, "all") if key in r]
    H = max(r["h"] for r in rs)
    cov = {}
    for h in range(1, H + 1):
        v = [(r["y_test"][h - 1] >= r[key][0][h - 1]) & (r["y_test"][h - 1] <= r[key][1][h - 1])
             for r in rs if r["h"] >= h]
        cov[h] = 100 * np.mean(v)
    return pd.Series(cov, name=key.upper())


def model_counts(results, selector="aic"):
    """Tableau 8 : nombre de fois où chaque modèle est retenu, par catégorie."""
    rows = []
    for r in subset(results, "all"):
        models = r["models"]
        if selector in ("aic", "bic"):
            best = min(models, key=lambda k: models[k][selector])
        else:
            best = r["best"]
        rows.append((best, r["category"]))
    c = Counter(rows)
    names = sorted({b for b, _ in rows}, key=lambda s: (s[4], s[6], s[8]))
    cats = ["yearly", "quarterly", "monthly", "other"]
    df = pd.DataFrame([[c.get((n, k), 0) for k in cats] for n in names], index=names, columns=cats)
    df["Total"] = df.sum(axis=1)
    return df


def component_margins(counts: pd.DataFrame):
    """Marges du tableau 8 : erreur, tendance, saison (comme le texte p. 449)."""
    tot = counts["Total"]
    out = {}
    for comp, pos in (("error", 4), ("trend", 6), ("seasonal", 8)):
        out[comp] = tot.groupby([n[pos] for n in tot.index]).sum().to_dict()
    return out
