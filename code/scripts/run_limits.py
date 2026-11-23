"""
Calculs du notebook 04 (limites et comparaisons), depuis un terminal.

À lancer dans un PowerShell HORS de VS Code (VS Code fermé), depuis le dossier code/ :
    python scripts/run_limits.py --status                       # état du cache
    python scripts/run_limits.py --part all --size light        # tout, version légère (~10-15 min)
    python scripts/run_limits.py --part synthetic --size full   # une partie, taille d'analyse
    python scripts/run_limits.py --part all --size full         # tout (~2 h, 1 processus)

Parties : residuals synthetic compare nyc positivity truncated holdout bounds multistart bootstrap
Résultats : ../results/limits/<partie>.pkl, lus par notebooks/04_limites_et_comparaisons.ipynb.
Interruption (Ctrl+C, coupure) sans perte : relancer la même commande reprend où on en était.
Le calcul se met en pause tout seul si la mémoire libre passe sous 1,5 Go.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ets import limits  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="*", default=["all"], help="parties à calculer (défaut : all)")
    ap.add_argument("--size", choices=["light", "full"], default="light")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="processus en parallèle (défaut 1 : le plus léger en RAM ; 2 au maximum)")
    ap.add_argument("--status", action="store_true", help="affiche l'état du cache et s'arrête")
    args = ap.parse_args()

    if args.status:
        print(limits.status().to_string())
        return
    parts = limits.PARTS if "all" in args.part else args.part
    for p in parts:
        if p not in limits.PARTS:
            raise SystemExit(f"partie inconnue : {p} (choix : {' '.join(limits.PARTS)})")
    for p in parts:
        t0 = time.perf_counter()
        print(f"\n===== {p} ({args.size}) : {limits.PART_DOC[p]}")
        done = limits.run_part(p, args.size, n_jobs=args.n_jobs)
        print(f"==> {p} : {len(done)} résultats ({limits.n_errors(done)} en erreur), "
              f"{(time.perf_counter() - t0) / 60:.1f} min")
    print("\n" + limits.status().to_string())


if __name__ == "__main__":
    main()
