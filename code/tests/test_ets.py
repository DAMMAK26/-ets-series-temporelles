"""
Vérifications de l'implémentation (lancer depuis le dossier code/ : python -m pytest tests -q
ou simplement python tests/test_ets.py).

1. La forme espace d'état (tableau 2) redonne exactement les récursions de lissage
   (tableau 1, forme P/Q/R/T) pour les 12 cellules.
2. Erreurs A et M : mêmes états filtrés et mêmes prévisions à paramètres identiques.
3. Comparaison avec statsmodels.ETSModel (modèles non amortis, paramètres fixés).
4. L'estimation retrouve approximativement les paramètres sur données simulées.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ets import (ETSParams, ETSSpec, ETSState, all_specs, ets_filter,  # noqa: E402
                 fit_ets, simulate)


def _table1_smoothing(spec, p, x0, y):
    """Implémentation indépendante du tableau 1 (forme lissage, équations (1)-(3))."""
    l, b = x0.l, x0.b
    S = None if x0.S is None else list(x0.S)
    mus = []
    phi = p.phi if spec.trend == "D" else 1.0
    for yt in y:
        s_old = S[-1] if S is not None else None
        # Q_t et prévision à un pas
        if spec.trend == "N":
            Q = l
        elif spec.trend in ("A", "D"):
            Q = l + b
        else:
            Q = l * b
        mu = Q if spec.seasonal == "N" else (Q + s_old if spec.seasonal == "A" else Q * s_old)
        mus.append(mu)
        # P_t
        P = yt if spec.seasonal == "N" else (yt - s_old if spec.seasonal == "A" else yt / s_old)
        l_new = p.alpha * P + (1 - p.alpha) * Q
        if spec.trend != "N":
            R = l_new / l if spec.trend == "M" else l_new - l
            b = p.beta * R + (phi - p.beta) * b
        if spec.seasonal != "N":
            T = yt - Q if spec.seasonal == "A" else yt / Q
            s_new = p.gamma * T + (1 - p.gamma) * s_old
            S = [s_new] + S[:-1]
        l = l_new
    return np.array(mus)


def _example(spec, n=60, seed=0):
    m = spec.m
    p = ETSParams(alpha=0.3, beta=0.2, gamma=0.25, phi=0.9)
    b0 = {"N": 0.0, "A": 0.5, "D": 0.5, "M": 1.01}[spec.trend]
    S = None
    if spec.has_season:
        base = np.sin(2 * np.pi * np.arange(m) / m)
        S = 5 * base if spec.seasonal == "A" else 1 + 0.2 * base
    x0 = ETSState(50.0, b0, S)
    y = simulate(spec, p, x0, n, sigma=0.02 if spec.error == "M" else 1.0, rng=seed)
    return p, x0, y


def test_table2_equals_table1():
    for spec in all_specs(m=4):
        if spec.error != "A":
            continue
        p, x0, y = _example(spec)
        fr = ets_filter(spec, p, x0, y)
        ref = _table1_smoothing(spec, p, x0, y)
        assert fr.valid, spec
        np.testing.assert_allclose(fr.mu, ref, rtol=1e-10, err_msg=spec.name)


def test_additive_vs_multiplicative_errors_same_point_forecasts():
    for spec_a in all_specs(m=4):
        if spec_a.error != "A":
            continue
        spec_m = ETSSpec("M", spec_a.trend, spec_a.seasonal, spec_a.m)
        p, x0, y = _example(spec_m)
        fa = ets_filter(spec_a, p, x0, y)
        fm = ets_filter(spec_m, p, x0, y)
        np.testing.assert_allclose(fa.mu, fm.mu, rtol=1e-12, err_msg=spec_a.name)


def test_against_statsmodels():
    try:
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    except ImportError:
        return
    for spec in all_specs(m=4):
        if spec.damped:
            continue  # statsmodels : mu_t = l + phi b (premier pas amorti), le papier : mu_t = l + b
        if spec.seasonal == "M":
            # statsmodels (0.15) utilise le niveau DÉJÀ mis à jour l_t dans la mise à jour
            # saisonnière multiplicative, alors que le tableau 2 du papier utilise l_{t-1}
            # (resp. l_{t-1}+b_{t-1}). Vérifié à la main sur le premier pas.
            # Écart volontaire : on reste fidèle au papier (voir fiche_technique.txt).
            continue
        p, x0, y = _example(spec)
        kw = dict(error="add" if spec.error == "A" else "mul",
                  trend={"N": None, "A": "add", "M": "mul"}[spec.trend],
                  seasonal={"N": None, "A": "add", "M": "mul"}[spec.seasonal],
                  initialization_method="known", initial_level=x0.l)
        if spec.has_trend:
            kw["initial_trend"] = x0.b
        if spec.has_season:
            kw["seasonal_periods"] = spec.m
            # statsmodels attend (s_{-m+1}, ..., s_0) ; notre état stocke (s_0, ..., s_{-m+1})
            kw["initial_seasonal"] = x0.S[::-1]
        mod = ETSModel(y, **kw)
        # paramétrisation de statsmodels (Hyndman et al. 2008) : beta_sm = alpha * beta_papier
        params = {"smoothing_level": p.alpha}
        if spec.has_trend:
            params["smoothing_trend"] = p.alpha * p.beta
        if spec.has_season:
            params["smoothing_seasonal"] = p.gamma
        with mod.fix_params(params):
            res = mod.fit(disp=False)
        ours = ets_filter(spec, p, x0, y).mu
        np.testing.assert_allclose(ours, res.fittedvalues, rtol=1e-8, err_msg=spec.name)


def test_estimation_recovers_parameters():
    spec = ETSSpec("A", "A", "N")
    p = ETSParams(alpha=0.4, beta=0.3)
    y = simulate(spec, p, ETSState(100.0, 1.0), 400, sigma=1.0, rng=1)
    f = fit_ets(y, spec, method="mle", init="full")
    assert abs(f.params.alpha - 0.4) < 0.1, f
    assert abs(f.params.beta - 0.3) < 0.15, f


def test_compiled_core_equals_python_reference():
    """5. Le noyau numba (_core) redonne exactement la référence Python (24 modèles, 5 critères)."""
    from ets.recursions import ets_filter_py, simulate_paths_py, simulate_paths
    from ets.estimation import objective_value
    from ets import _core
    for spec in all_specs(m=4):
        p, x0, y = _example(spec)
        for H in (0, 3):
            ref = ets_filter_py(spec, p, x0, y, H_multi=H)
            new = ets_filter(spec, p, x0, y, H_multi=H)
            assert ref.valid == new.valid, spec
            np.testing.assert_allclose(new.mu, ref.mu, rtol=1e-12, err_msg=spec.name)
            np.testing.assert_allclose(new.states[-1].l, ref.states[-1].l, rtol=1e-12)
            if spec.has_season:
                np.testing.assert_allclose(new.states[-1].S, ref.states[-1].S, rtol=1e-12)
        ref3 = ets_filter_py(spec, p, x0, y, H_multi=3)
        err, trend, seas, m = _core.codes(spec)
        for method, code in _core.METHOD_CODE.items():
            v_ref = objective_value(ref3, y, method)
            v_new = _core.objective_core(np.asarray(y, float), err, trend, seas, m, p.alpha,
                                         p.beta, p.gamma, p.phi, x0.l, x0.b,
                                         _core.season_array(spec, x0.S), code)
            np.testing.assert_allclose(v_new, v_ref, rtol=1e-10, err_msg=f"{spec.name} {method}")
        a = simulate_paths_py(spec, p, ets_filter_py(spec, p, x0, y).states[-1], 6, 50,
                              sigma=0.01, rng=3)
        b = simulate_paths(spec, p, ets_filter_py(spec, p, x0, y).states[-1], 6, 50,
                           sigma=0.01, rng=3)
        np.testing.assert_allclose(a, b, rtol=1e-12, err_msg=spec.name)


def test_naive2_and_seasonality_test():
    """6. Naive2 (benchmark M3) : désaisonnalisation multiplicative et test ACF à 90 %."""
    from ets.benchmarks import naive2_forecast, seasonality_test
    rng = np.random.default_rng(0)
    t = np.arange(72)
    seasonal = 100 * (1 + 0.3 * np.sin(2 * np.pi * t / 12)) + rng.normal(0, 1, 72)
    flat = 100 + rng.normal(0, 1, 72)
    assert seasonality_test(seasonal, 12)
    assert not seasonality_test(flat, 12)
    f = naive2_forecast(flat, 12, 6)
    np.testing.assert_allclose(f, flat[-1])          # pas de saison -> marche aléatoire




# =============================================================================
# Notebooks 05 à 07 : réponses impulsionnelles, en ligne, détection, transformations
# =============================================================================
def test_irf_closed_forms_and_arima_equivalence():
    """psi de A,N,N = alpha ; A,A,N = ARIMA(0,2,2) ; A,N,N = ARIMA(0,1,1) (convention du papier)."""
    from ets import parse_spec
    from ets.irf import arima_psi, psi_weights
    a = 0.3
    assert np.allclose(psi_weights(parse_spec("A,N,N"), ETSParams(a), 6), [1] + [a] * 5)
    assert np.allclose(psi_weights(parse_spec("A,N,N"), ETSParams(a), 6), arima_psi([], [a - 1], 1, 6))
    a, b = 0.4, 0.2
    bs = a * b                                    # le papier met à jour la pente par alpha * beta * e
    psi = psi_weights(parse_spec("A,A,N"), ETSParams(a, b), 8)
    assert np.allclose(psi, arima_psi([], [a + bs - 2, 1 - a], 2, 8))


def test_girf_equals_closed_form_for_linear_models():
    from ets import parse_spec
    from ets.irf import girf, psi_weights
    for name, p, st in (("A,A,N", ETSParams(0.4, 0.2), ETSState(10.0, 1.0)),
                        ("A,N,A", ETSParams(0.3, gamma=0.2), ETSState(10.0, 0.0, np.zeros(4)))):
        sp = parse_spec(name, 4)
        g = girf(sp, p, st, 10, 2.0, 1.0, n_paths=50)
        assert np.allclose(g["mean"], 2.0 * psi_weights(sp, p, 10), atol=1e-9)


def test_frequency_response_is_fourier_transform_of_weights():
    from ets import parse_spec
    from ets.irf import frequency_response, smoothing_weights
    sp, p = parse_spec("A,A,N"), ETSParams(0.4, 0.3)
    om = np.linspace(0, np.pi, 7)
    k = smoothing_weights(sp, p, 3000)
    ft = np.array([np.sum(k * np.exp(-1j * o * np.arange(3000))) for o in om])
    assert np.allclose(frequency_response(sp, p, om), ft, atol=1e-8)


def test_forecastability_region_simple_exponential_smoothing():
    """A,N,N : D = 1 - alpha, prévisible si 0 < alpha < 2 (Hyndman, Akram & Archibald 2008)."""
    from ets import parse_spec
    from ets.irf import is_forecastable
    sp = parse_spec("A,N,N")
    assert is_forecastable(sp, ETSParams(1.9)) and not is_forecastable(sp, ETSParams(2.1))


def test_online_filter_and_rml():
    from ets import parse_spec
    from ets.online import rml
    sp = parse_spec("A,N,N")
    y = simulate(sp, ETSParams(0.3), ETSState(100.0), 2000, sigma=1.0, rng=3)
    r0 = rml(y[:80], sp, np.array([0.3]), ETSState(100.0), gain="none")
    assert np.allclose(r0["mu"], ets_filter(sp, ETSParams(0.3), ETSState(100.0), y[:80]).mu)
    r = rml(y, sp, np.array([0.7]), ETSState(100.0))
    assert abs(r["theta"][-1, 0] - 0.3) < 0.05


def test_hmm_weights_limits():
    from ets.online import hmm_weights
    rng = np.random.default_rng(0)
    LL = rng.normal(size=(50, 3))
    Wb, _ = hmm_weights(LL, "bayes")
    Wf, _ = hmm_weights(LL, "fixed_share", a=0.0)
    assert np.allclose(Wb, Wf)                       # Fixed-Share avec a = 0 : moyenne bayésienne
    W1, _ = hmm_weights(LL[:, :1], "fixed_share", a=0.1)
    assert np.allclose(W1, 1.0)                      # un seul expert : poids 1


def test_cusum_detects_shift():
    from ets.detection import cusum
    rng = np.random.default_rng(1)
    delays = []
    for i in range(20):
        z = np.r_[rng.normal(0, 1, 100), rng.normal(3, 1, 50)]
        al = [a for a in cusum(z)["alarms"] if a >= 100]
        delays.append(al[0] - 100)
    assert np.mean(delays) < 10


def test_transforms_are_invertible():
    from ets.extensions import boxcox, inv_boxcox, inv_yeojohnson, yeojohnson
    y = np.array([-3.0, -0.5, 0.0, 0.7, 5.0])
    for lam in (-0.5, 0.0, 0.5, 1.0, 2.0):
        assert np.allclose(inv_yeojohnson(yeojohnson(y, lam), lam), y)
        assert np.allclose(inv_boxcox(boxcox(np.abs(y) + 1, lam), lam), np.abs(y) + 1)
    assert np.allclose(boxcox(y + 4, 1.0), y + 3)     # lambda = 1 : simple translation


def test_ets_cost_pelt_finds_dynamics_change():
    from ets.detection import pelt
    rng = np.random.default_rng(2)
    l, y = 100.0, []
    for t in range(240):
        al, sg = (0.05, 1.0) if t < 120 else (0.6, 2.5)
        e = rng.normal(0, sg)
        y.append(l + e)
        l += al * e
    bk = pelt(np.array(y), "ets")
    assert any(abs(b - 120) <= 12 for b in bk)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
