"""
Style commun des figures des notebooks 05 à 07 (même palette que les notebooks 01 à 04)
et enregistrement des figures dans rapport/figures/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from .paths import FIGURES

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
PINK, OCHRE, SKY, AMBER, GREEN, PURPLE = "#c2417a", "#8a6d1e", "#3d9ad1", "#d68b2f", "#5b8c3a", "#9a5fb5"
PAL = [BLUE, ORANGE, AQUA, VIOLET, PINK, OCHRE, INK2, SKY, AMBER, GREEN, PURPLE]


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
        "axes.prop_cycle": plt.cycler(color=PAL),
    })


def save(fig, name):
    """Enregistre la figure dans rapport/figures/<name>.png et la renvoie."""
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, f"{name}.png"))
    return fig


def band(ax, x, lo, hi, color, alpha=0.2, label=None):
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0, label=label)


def bootstrap_ci(x, stat=np.median, B=2000, level=0.95, seed=0):
    """Intervalle de confiance bootstrap (percentile) d'une statistique d'un échantillon 1D."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    s = np.array([stat(x[i]) for i in idx])
    a = (1 - level) / 2
    return stat(x), np.quantile(s, a), np.quantile(s, 1 - a)


def ci_table(df, by, col, stat=np.median, **kw):
    """Tableau stat [IC] de df[col] par groupes `by`."""
    import pandas as pd
    rows = {}
    for k, g in df.groupby(by):
        v, lo, hi = bootstrap_ci(g[col].to_numpy(), stat=stat, **kw)
        rows[k] = {"valeur": v, "IC bas": lo, "IC haut": hi, "n": int(g[col].notna().sum())}
    return pd.DataFrame(rows).T
