"""
Benchmarks de la compétition M3 et test de saisonnalité.

- seasonality_test : test d'autocorrélation à 90 % utilisé par M3 (Makridakis & Hibon, 2000)
  pour décider si une série est désaisonnalisée (Naive2, SES désaisonnalisé, Theta).
  |r_m| > 1.645 sqrt((1 + 2 sum_{k<m} r_k^2) / n), appliqué si n >= 3m.
  Code de référence : benchmarks officiels M4 (Makridakis et al.), même règle.

- naive2_forecast : marche aléatoire sur la série désaisonnalisée (décomposition
  classique multiplicative), puis resaisonnalisation. C'est la ligne "Naive2" des
  tableaux 9-15 : la recalculer et retrouver les chiffres publiés valide le chargement
  des données, le découpage apprentissage/test et le calcul du sMAPE.

Le papier de 2002 ne précise pas comment il décide qu'une série a une "saisonnalité
évidente" (fin de la section 3). Il annonce 862 séries saisonnières sur 3003 dans M3
(tableau 10), alors que 2184 séries sont trimestrielles ou mensuelles : il applique donc
un test. On propose ce test M3 comme hypothèse de reconstruction (à vérifier : il doit
redonner environ 862).
"""
import numpy as np

from .initialization import centered_moving_average


def acf(x, k):
    x = np.asarray(x, float)
    xm = x - x.mean()
    return float(np.sum(xm[k:] * xm[:-k]) / np.sum(xm ** 2))


def seasonality_test(y, m, tcrit=1.645):
    """True si la série présente une saisonnalité de période m (test ACF à 90 % de M3)."""
    y = np.asarray(y, float)
    n = len(y)
    if m < 2 or n < 3 * m:
        return False
    s = 1.0 + 2.0 * sum(acf(y, k) ** 2 for k in range(1, m))
    limit = tcrit * np.sqrt(s / n)
    return abs(acf(y, m)) > limit


def multiplicative_seasonal_indices(y, m):
    """
    Indices saisonniers de la décomposition classique multiplicative, un par instant
    de la série (périodiques, moyenne 1 sur une période).
    """
    y = np.asarray(y, float)
    n = len(y)
    f = centered_moving_average(y, m)
    ratio = y / f
    idx = np.array([np.nanmean(ratio[j::m]) for j in range(m)])
    idx = idx * m / idx.sum()
    return np.array([idx[t % m] for t in range(n)]), idx


def naive2_forecast(y, m, H, seasonal=None):
    """Naive2 de M3 : naïf sur données désaisonnalisées (si le test de saisonnalité passe)."""
    y = np.asarray(y, float)
    n = len(y)
    if seasonal is None:
        seasonal = seasonality_test(y, m)
    if not seasonal:
        return np.full(H, y[-1])
    s_in, idx = multiplicative_seasonal_indices(y, m)
    last = y[-1] / s_in[-1]
    s_out = np.array([idx[(n + h) % m] for h in range(H)])
    return last * s_out
