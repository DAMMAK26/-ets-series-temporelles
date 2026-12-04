"""
Calculs des notebooks 05 (extensions), 06 (estimation en ligne) et 07 (utilisations).

Depuis le dossier code/ :
    python scripts/run_research.py --status
    python scripts/run_research.py --part all --size light
    python scripts/run_research.py --part rml experts --size full
Résultats : ../results/{extensions,online,usage}/<partie>.pkl (reprise automatique).
Un seul processus ; pause automatique si la mémoire libre passe sous 1,5 Go.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from ets import research  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="*", default=["all"])
    ap.add_argument("--size", choices=["light", "full"], default="light")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        print(research.status().to_string())
        return
    parts = list(research.PARTS) if a.part == ["all"] else a.part
    for p in parts:
        t0 = time.perf_counter()
        research.run_part(p, a.size)
        print(f"== {p} ({a.size}) terminé en {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
