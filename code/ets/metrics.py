"""
Mesures d'erreur et de calibration utilisées par le papier.

    MAPE  : compétition M (section 5)
    sMAPE : compétition M3 (section 6), définition de Makridakis & Hibon (2000)
    coverage : proportion de valeurs futures dans l'intervalle (tableaux 3 et 5)
"""
import numpy as np


def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return 100.0 * np.mean(np.abs((y_true - y_pred) / y_true))


def smape(y_true, y_pred):
    """sMAPE de M3 : 200 |y - F| / (y + F), en %."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return 100.0 * np.mean(2.0 * np.abs(y_true - y_pred) / (y_true + y_pred))


def mse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return np.mean((y_true - y_pred) ** 2)


def coverage(y_true, lower, upper):
    """Proportion des y_true dans [lower, upper], en %."""
    y_true = np.asarray(y_true, float)
    return 100.0 * np.mean((y_true >= lower) & (y_true <= upper))
