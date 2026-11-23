"""
Lance l'algorithme automatique du papier sur M3 et sauvegarde les résultats.

Exemples (depuis le dossier code/) :
    python scripts/run_m3.py                          # config du papier : AMSE + init full, 3003 séries
    python scripts/run_m3.py --preset methods         # 5 critères (MLE, MSE, MAPE, AMSE, Sigma), init full
    python scripts/run_m3.py --preset inits           # AMSE x (heuristic, two_stage, full)
    python scripts/run_m3.py --preset all             # tout (paper + methods + inits)
    python scripts/run_m3.py --sample 50              # test rapide : 50 séries par catégorie
    python scripts/run_m3.py --method mle --init two_stage --categories monthly

Résultats : ../results/m3_<method>_<init>[_s<N>].pkl, exploités par notebooks/02.
Le calcul peut être interrompu (Ctrl+C) et relancé : il reprend où il s'était arrêté.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ets.experiments import run_m3  # noqa: E402
from ets.m3data import load_m3  # noqa: E402

RESULTS = os.path.normpath(os.path.join(HERE, "..", "..", "results"))

PRESETS = {
    "paper": [("amse", "full")],
    "methods": [(m, "full") for m in ("amse", "mse", "mle", "mape", "sigma")],
    "inits": [("amse", i) for i in ("heuristic", "two_stage", "full")],
}
PRESETS["all"] = list(dict.fromkeys(PRESETS["paper"] + PRESETS["methods"] + PRESETS["inits"]))


def stratified_sample(series, k, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for cat in dict.fromkeys(s.category for s in series):
        group = [s for s in series if s.category == cat]
        idx = np.sort(rng.choice(len(group), size=min(k, len(group)), replace=False))
        out += [group[i] for i in idx]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--method", default="amse")
    ap.add_argument("--init", default="full")
    ap.add_argument("--categories", nargs="*", default=None,
                    help="yearly quarterly monthly other (défaut : toutes)")
    ap.add_argument("--sample", type=int, default=0, help="N séries tirées par catégorie (0 = toutes)")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="processus en parallèle (défaut 1 : le plus léger en RAM ; 2 au maximum)")
    ap.add_argument("--out-dir", default=RESULTS)
    args = ap.parse_args()

    series = load_m3(args.categories)
    suffix = ""
    if args.sample:
        series = stratified_sample(series, args.sample)
        suffix = f"_s{args.sample}"
    if args.categories:
        suffix += "_" + "-".join(args.categories)

    configs = PRESETS[args.preset] if args.preset else [(args.method, args.init)]
    for method, init in configs:
        path = os.path.join(args.out_dir, f"m3_{method}_{init}{suffix}.pkl")
        t0 = time.perf_counter()
        res = run_m3(series, method, init, out_path=path, n_jobs=args.n_jobs)
        n_err = sum("error" in r for r in res)
        print(f"==> {path} : {len(res)} séries ({n_err} en erreur), "
              f"{(time.perf_counter() - t0) / 60:.1f} min\n")


if __name__ == "__main__":
    main()
