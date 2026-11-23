"""
Expériences sur M3 (section 6 du papier) et protocole de la section 5 appliqué à M3.

run_series(series, method, init) applique l'algorithme automatique (section 4.2) à UNE
série et renvoie un dictionnaire sérialisable avec :
    - pour CHAQUE modèle ajusté : AIC, BIC, L*, paramètres, prévisions sur l'horizon M3
      (permet ensuite, sans recalcul : sélection AIC vs BIC vs oracle, tableau 8, etc.) ;
    - le modèle retenu par l'AIC et ses intervalles à 95 % (5000 trajectoires,
      paramétriques = PPI et rééchantillonnage des résidus = NPPI, tableaux 3 et 5),
      ainsi que la part de trajectoires sorties du domaine du modèle ;
    - la prévision Naive2 (contrôle du pipeline) et le résultat du test de saisonnalité.

run_m3(...) l'applique à toutes les séries (1 processus par défaut) avec sauvegarde
régulière : on peut interrompre et relancer, les séries déjà faites sont sautées.
"""
import contextlib
import os
import pickle
import time
import warnings

import numpy as np

from .auto import auto_ets
from .benchmarks import naive2_forecast, seasonality_test


MIN_FREE_GB = 1.5   # en dessous, on met le calcul en pause (machine 10 Go, VS Code + R ouverts)


def wait_for_memory(min_free_gb=MIN_FREE_GB, verbose=True):
    """
    Garde-fou mémoire : tant que la RAM disponible ou la mémoire « commit » libre
    (RAM + fichier d'échange, c'est elle qui fait planter les applications sous Windows)
    passe sous min_free_gb, on attend au lieu de continuer à allouer.
    """
    try:
        import psutil
    except ImportError:
        return
    warned = False
    while True:
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        free = min(vm.available, vm.available + sw.free) / 2**30
        if free >= min_free_gb:
            if warned and verbose:
                print(f"  mémoire revenue ({free:.1f} Go libres), reprise", flush=True)
            return
        if not warned and verbose:
            print(f"  ⚠ seulement {free:.1f} Go libres : pause (fermer des applications pour reprendre)",
                  flush=True)
            warned = True
        time.sleep(15)


def parallel_map(n_jobs):
    """
    Contexte qui renvoie une fonction run(func, list_of_args).
    n_jobs = 1 : boucle simple dans le processus courant (aucun processus lancé, ~170 Mo).
    n_jobs > 1 : joblib (chaque processus ajoute ~170 Mo et un cœur chargé à 100 %).
    """
    if n_jobs == 1:
        return contextlib.nullcontext(lambda func, args: [func(*a) for a in args])
    from joblib import Parallel, delayed

    @contextlib.contextmanager
    def ctx():
        ensure_worker_path()
        with Parallel(n_jobs=n_jobs) as par:
            yield lambda func, args: par(delayed(func)(*a) for a in args)
    return ctx()


def ensure_worker_path():
    """
    Les processus joblib (loky, démarrage « spawn » sous Windows) n'héritent pas de
    sys.path : un notebook qui fait sys.path.insert(0, "../code") les verrait échouer
    (« A task has failed to un-serialize »). On ajoute donc le dossier parent du
    paquet ets à PYTHONPATH, qui est, lui, transmis aux processus.
    """
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([root] + parts)


def run_series(s, method="amse", init="full", n_paths=5000, seed=0, intervals=True):
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = auto_ets(s.y_train, m=s.m, method=method, init=init, criterion="aic")
    models = {}
    for f in res.fits:
        models[f.spec.name] = {
            "aic": f.aic, "bic": f.bic, "lstar": f.lstar, "k": f.spec.n_params,
            "k_states": f.spec.n_free_states, "sigma2": f.sigma2,
            "params": {n: float(getattr(f.params, n)) for n in f.spec.param_names},
            "forecast": f.forecast(s.h),
        }
    out = {
        "id": s.id, "category": s.category, "m": s.m, "h": s.h, "n": s.n,
        "y_test": s.y_test, "naive2": naive2_forecast(s.y_train, s.m, s.h),
        "seasonal_test": bool(seasonality_test(s.y_train, s.m)),
        "best": res.best.spec.name, "models": models, "failures": res.failures,
        "method": method, "init": init,
    }
    if intervals:
        best = res.best
        rng = np.random.default_rng(seed)
        for kind, key in (("parametric", "ppi"), ("residual", "nppi")):
            if kind == "parametric":
                paths, bad = _paths(best, s.h, n_paths, rng, None)
            else:
                paths, bad = _paths(best, s.h, n_paths, rng, best.residuals)
            lo, hi = np.nanquantile(paths, [0.025, 0.975], axis=0)
            out[key] = (lo, hi)
            out[key + "_invalid"] = float(bad.mean())
    out["time"] = time.perf_counter() - t0
    return out


def _paths(fit, H, n_paths, rng, residuals):
    from .recursions import simulate_paths
    sigma = None if residuals is not None else np.sqrt(fit.sigma2)
    return simulate_paths(fit.spec, fit.params, fit.final_state, H, n_paths, sigma=sigma,
                          residuals=residuals, rng=rng, return_invalid=True)


def _safe_run(s, method, init, seed):
    try:
        return run_series(s, method, init, seed=seed)
    except Exception as exc:  # une série qui échoue ne doit pas arrêter tout le calcul
        return {"id": s.id, "category": s.category, "error": repr(exc)}


def run_m3(series, method="amse", init="full", out_path=None, n_jobs=1, chunk=32,
           seed=0, verbose=True):
    """Lance run_series sur toutes les séries, avec reprise possible (n_jobs=1 par défaut)."""
    done = {}
    if out_path and os.path.exists(out_path):
        with open(out_path, "rb") as fh:
            done = {r["id"]: r for r in pickle.load(fh)}
    todo = [s for s in series if s.id not in done]
    if verbose:
        print(f"{method}/{init} : {len(done)} séries déjà faites, {len(todo)} à faire, n_jobs={n_jobs}")
    t0 = time.perf_counter()
    with parallel_map(n_jobs) as run:
        for i in range(0, len(todo), chunk):
            wait_for_memory(verbose=verbose)
            batch = todo[i:i + chunk]
            for r in run(_safe_run, [(s, method, init, seed + j) for j, s in enumerate(batch, start=i)]):
                done[r["id"]] = r
            if out_path:
                _save(done, out_path)
            if verbose:
                k = i + len(batch)
                el = time.perf_counter() - t0
                print(f"  {k}/{len(todo)}  écoulé {el / 60:.1f} min, "
                      f"reste ~{el / k * (len(todo) - k) / 60:.1f} min", flush=True)
    order = {s.id: i for i, s in enumerate(series)}
    return sorted(done.values(), key=lambda r: order.get(r["id"], 1e9))


def _save(done, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(list(done.values()), fh)
    os.replace(tmp, path)


def load_results(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
