"""
Simulations de Monte Carlo de la section 7 du papier (tableau 16), depuis un terminal.

Exemples (depuis le dossier code/) :
    python scripts/run_mc.py                        # protocole du papier : 8 modèles x 5000 séries, n = 100, AMSE
    python scripts/run_mc.py --method mle           # même chose avec estimation MLE (diagnostic section 7 du nb 03)
    python scripts/run_mc.py --sensitivity          # n = 50, 100, 200 avec --n-series séries par modèle
    python scripts/run_mc.py --n-series 100         # version légère (~1-2 min)

Résultats : ../results/mc_n<n>_s<n_series>_<method>_full_paper.pkl, lus par notebooks/03.
Le calcul peut être interrompu (Ctrl+C) et relancé : il reprend où il s'était arrêté.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ets.montecarlo import run_mc  # noqa: E402

RESULTS = os.path.normpath(os.path.join(HERE, "..", "..", "results"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="longueur des séries simulées (défaut 100)")
    ap.add_argument("--n-series", type=int, default=5000, help="séries par modèle (papier : 5000)")
    ap.add_argument("--method", default="amse", help="critère d'estimation : amse (papier), mle, mse, ...")
    ap.add_argument("--sensitivity", action="store_true", help="lance n = 50, 100 et 200")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="processus en parallèle (défaut 1 : le plus léger en RAM ; 2 au maximum)")
    ap.add_argument("--out-dir", default=RESULTS)
    args = ap.parse_args()

    ns = (50, 100, 200) if args.sensitivity else (args.n,)
    for n in ns:
        path = os.path.join(args.out_dir, f"mc_n{n}_s{args.n_series}_{args.method}_full_paper.pkl")
        t0 = time.perf_counter()
        df = run_mc(n=n, n_series=args.n_series, method=args.method, out_path=path, n_jobs=args.n_jobs)
        n_err = df["error"].notna().sum() if "error" in df else 0
        print(f"==> {path} : {len(df)} séries ({n_err} en erreur), "
              f"{(time.perf_counter() - t0) / 60:.1f} min\n")


if __name__ == "__main__":
    main()
