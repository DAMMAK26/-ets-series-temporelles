"""
Algorithme de prévision automatique : section 4.2 du papier.

    1. Pour chaque série, ajuster tous les modèles admissibles (parmi les 24).
    2. Retenir le meilleur selon l'AIC.
    3. Prévoir avec ce modèle pour l'horizon demandé.
    4. Intervalles de prévision par simulation de 5000 trajectoires futures
       (bootstrap paramétrique gaussien ou rééchantillonnage des résidus).
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimation import ETSFit, fit_ets
from .spec import ETSSpec, admissible_specs


@dataclass
class AutoETSResult:
    best: ETSFit
    fits: list            # tous les ajustements réussis
    failures: dict        # modèle -> message d'erreur
    criterion: str

    def table(self) -> pd.DataFrame:
        """Tableau récapitulatif de tous les modèles, trié par critère."""
        rows = [f.summary() for f in self.fits]
        df = pd.DataFrame(rows)
        key = self.criterion.upper()
        return df.sort_values(key).reset_index(drop=True)


def auto_ets(y, m: int = 1, method: str = "amse", init: str = "full", criterion: str = "aic",
             specs=None, count_states_in_aic: bool = False, verbose: bool = False,
             admissibility: str = "strict") -> AutoETSResult:
    """
    Ajuste tous les modèles admissibles et sélectionne le meilleur.

    y         : série (1D)
    m         : période saisonnière (1 = non saisonnier)
    method    : critère d'ajustement des paramètres (le papier retient 'amse')
    init      : stratégie pour les états initiaux (le papier retient 'full' pour M3)
    criterion : 'aic' (papier) ou 'bic'
    specs     : liste optionnelle de modèles candidats (par défaut : admissibles)
    admissibility : 'strict' (défaut) ou 'paper' (lecture littérale, voir spec.admissible_specs)
    """
    y = np.asarray(y, dtype=float)
    candidates = specs if specs is not None else admissible_specs(y, m, admissibility)
    fits, failures = [], {}
    for spec in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = fit_ets(y, spec, method=method, init=init,
                            count_states_in_aic=count_states_in_aic)
            fits.append(f)
            if verbose:
                print(f)
        except Exception as exc:  # modèle non estimable sur cette série
            failures[spec.name] = str(exc)
            if verbose:
                print(f"{spec.name} : échec ({exc})")
    if not fits:
        raise RuntimeError("aucun modèle n'a pu être ajusté")
    best = min(fits, key=lambda f: getattr(f, criterion))
    return AutoETSResult(best=best, fits=fits, failures=failures, criterion=criterion)
