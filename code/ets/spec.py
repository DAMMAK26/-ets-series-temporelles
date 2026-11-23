"""
Spécification des 24 modèles ETS de Hyndman, Koehler, Snyder & Grose (2002).

Un modèle est défini par trois composantes :
    - error    : 'A' (additive)  ou 'M' (multiplicative)          -> section 3 du papier
    - trend    : 'N', 'A', 'M' ou 'D' (amortie / damped)           -> lignes des tableaux 1 et 2
    - seasonal : 'N', 'A' ou 'M'                                    -> colonnes des tableaux 1 et 2

La grille tendance x saison donne les 12 méthodes de lissage (tableau 1) ;
le choix du type d'erreur double la grille -> 24 modèles espace d'état (tableau 2).

Notation :
    - notation du papier : cellule "AM" = tendance A, saison M (le type d'erreur est à part)
    - notation moderne   : ETS(E,T,S), ex. ETS(M,A,M)
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

ERRORS = ("A", "M")
TRENDS = ("N", "A", "M", "D")
SEASONALS = ("N", "A", "M")


@dataclass(frozen=True)
class ETSSpec:
    error: str
    trend: str
    seasonal: str
    m: int = 1  # période saisonnière (1 = pas de saisonnalité)

    def __post_init__(self):
        if self.error not in ERRORS:
            raise ValueError(f"error doit être dans {ERRORS}")
        if self.trend not in TRENDS:
            raise ValueError(f"trend doit être dans {TRENDS}")
        if self.seasonal not in SEASONALS:
            raise ValueError(f"seasonal doit être dans {SEASONALS}")
        if self.seasonal != "N" and self.m < 2:
            raise ValueError("un modèle saisonnier demande une période m >= 2")

    # ------------------------------------------------------------------ noms
    @property
    def name(self) -> str:
        """Notation moderne ETS(E,T,S)."""
        return f"ETS({self.error},{self.trend},{self.seasonal})"

    @property
    def cell(self) -> str:
        """Notation du papier (cellule du tableau 1) : tendance + saison."""
        return f"{self.trend}{self.seasonal}"

    def __str__(self):
        return self.name

    # ------------------------------------------------------- composantes
    @property
    def has_trend(self) -> bool:
        return self.trend != "N"

    @property
    def damped(self) -> bool:
        return self.trend == "D"

    @property
    def has_season(self) -> bool:
        return self.seasonal != "N"

    @property
    def param_names(self) -> list:
        """Paramètres de lissage theta = (alpha, beta, gamma, phi) présents dans le modèle."""
        names = ["alpha"]
        if self.has_trend:
            names.append("beta")
        if self.has_season:
            names.append("gamma")
        if self.damped:
            names.append("phi")
        return names

    @property
    def n_params(self) -> int:
        """p utilisé dans l'AIC du papier : nombre de paramètres de theta (états initiaux NON comptés)."""
        return len(self.param_names)

    @property
    def n_states(self) -> int:
        """Dimension de X0 = (l0, b0, s0, ..., s_{-m+1})."""
        return 1 + int(self.has_trend) + (self.m if self.has_season else 0)

    @property
    def n_free_states(self) -> int:
        """Dimension libre de X0 : les indices saisonniers sont contraints (somme 0 ou m)."""
        return 1 + int(self.has_trend) + (self.m - 1 if self.has_season else 0)

    @property
    def is_multiplicative_somewhere(self) -> bool:
        return "M" in (self.trend, self.seasonal)


def all_specs(m: int = 1) -> list:
    """Les 24 modèles (ou 8 si m == 1 : seuls les non saisonniers ont un sens)."""
    specs = []
    for e, t, s in product(ERRORS, TRENDS, SEASONALS):
        if s != "N" and m < 2:
            continue
        specs.append(ETSSpec(e, t, s, m if s != "N" else 1))
    return specs


def admissible_specs(y, m: int = 1, admissibility: str = "strict") -> list:
    """
    Modèles admissibles pour la série y (section 3, fin de la page 443).

    admissibility = "paper" (lecture littérale du papier) :
      - erreur multiplicative : exclue s'il y a des zéros ou des valeurs négatives ;
      - erreur additive avec tendance ou saison multiplicative : exclue s'il y a des zéros
        (les valeurs négatives ne sont pas mentionnées : ces modèles restent candidats) ;
    admissibility = "strict" (défaut) :
      - toute composante multiplicative est exclue dès qu'une valeur est <= 0.
    Dans les deux cas : pas de saisonnalité évidente (m < 2) -> aucun modèle saisonnier.

    Les deux règles coïncident sur M et M3 (séries strictement positives). Elles diffèrent
    dans la section 7 : le tableau 17 simule ETS(A,M,N) avec l0 = 0.1 et sigma = 0.15,
    ce qui produit presque toujours des valeurs négatives ; seule la règle "paper"
    laisse le vrai modèle parmi les candidats.
    """
    if admissibility not in ("paper", "strict"):
        raise ValueError("admissibility doit valoir 'paper' ou 'strict'")
    y = np.asarray(y, dtype=float)
    positive = bool(np.all(y > 0))
    has_zero = bool(np.any(y == 0))
    out = []
    for spec in all_specs(m):
        if spec.error == "M" and not positive:
            continue
        if spec.is_multiplicative_somewhere:
            if admissibility == "strict" and not positive:
                continue
            if admissibility == "paper" and has_zero:
                continue
        out.append(spec)
    return out


def parse_spec(name: str, m: int = 1) -> ETSSpec:
    """'ETS(A,D,M)', 'ADM' ou 'A,D,M' -> ETSSpec."""
    s = name.upper().replace("ETS", "").replace("(", "").replace(")", "").replace(",", "").strip()
    if len(s) != 3:
        raise ValueError(f"nom de modèle non reconnu : {name}")
    e, t, se = s
    return ETSSpec(e, t, se, m if se != "N" else 1)
