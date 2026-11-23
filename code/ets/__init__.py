"""
Implémentation fidèle de :
    Hyndman, Koehler, Snyder & Grose (2002),
    "A state space framework for automatic forecasting using exponential smoothing methods",
    International Journal of Forecasting 18, 439-454.

Modules :
    spec            : les 24 modèles ETS(E,T,S) et leur admissibilité
    recursions      : tableaux 1 et 2 (filtrage, prévision, simulation)
    initialization  : initialisation heuristique (section 4.1)
    estimation      : critères MLE/MSE/MAPE/AMSE/Sigma, contraintes, AIC (sections 4-5)
    auto            : algorithme automatique (section 4.2)
    metrics         : MAPE, sMAPE, couverture
"""
from .spec import ETSSpec, all_specs, admissible_specs, parse_spec
from .recursions import (ETSParams, ETSState, ets_filter, forecast_from_state,
                         simulate, simulate_paths)
from .initialization import initial_params, initial_states
from .estimation import ETSFit, fit_ets, lstar
from .auto import AutoETSResult, auto_ets
from .metrics import mape, smape, mse, coverage

__all__ = [
    "ETSSpec", "all_specs", "admissible_specs", "parse_spec",
    "ETSParams", "ETSState", "ets_filter", "forecast_from_state", "simulate", "simulate_paths",
    "initial_params", "initial_states",
    "ETSFit", "fit_ets", "lstar",
    "AutoETSResult", "auto_ets",
    "mape", "smape", "mse", "coverage",
]
