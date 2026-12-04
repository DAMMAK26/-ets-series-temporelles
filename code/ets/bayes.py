"""
ETS bayésien à innovations de Student et échelle dépendant du niveau (notebook 05, §2b).

Inspiré des modèles LGT/SGT (Smyl et al., package R `Rlgt`) et de l'article « Fast Gibbs
sampling for the Local-Seasonal-Global Trend Bayesian exponential smoothing model » (2025,
fiche de lecture du cours) : même idée de vraisemblance (Student + échelle sigma * mu^tau),
mais appliquée aux récursions ETS du papier, avec un MCMC générique (Metropolis adaptatif).

Modèle (forme à erreur brute du papier, e_t = y_t - mu_t, récursions inchangées) :
    mu_t   = h(x_{t-1})                       (tableau 2)
    e_t    = s_t * u_t ,  u_t ~ Student(nu)    (loi de Student standard)
    s_t    = sigma * (|mu_t| / ybar)^tau      (tau = 0 : erreur additive ; tau = 1 : relative)
    x_t    = f(x_{t-1}) + g(x_{t-1}) e_t
Paramètres : theta = (alpha, [beta], [gamma], [phi]) ; sigma ; tau ; nu.
État initial x_0 : FIXÉ à l'estimation du maximum de vraisemblance gaussien (approche
« bayésienne empirique » sur x_0, choix assumé pour garder un MCMC de faible dimension).

A priori : alpha, beta, gamma ~ U(0, 1) ; phi ~ U(0.8, 0.98) ; tau ~ U(0, 1) ;
sigma ~ demi-Cauchy(0, s_y) avec s_y = écart-type des différences ; nu - 2 ~ Gamma(2, 0.1).
Échantillonneur : Metropolis par marche aléatoire dans l'espace transformé (logit / log),
covariance adaptée pendant le chauffage (Haario et al. 2001), plusieurs chaînes,
diagnostic R-hat (Gelman-Rubin, version « split ») et taille d'échantillon effective.
"""
import numpy as np
from scipy.special import expit, gammaln, logit

from .estimation import fit_ets
from .recursions import ETSParams, ets_filter, one_step_mean, update_state
from .spec import ETSSpec

PHI_LO, PHI_HI = 0.8, 0.98


class BayesETS:
    def __init__(self, y, spec: ETSSpec, x0=None):
        self.y = np.asarray(y, float)
        self.spec = ETSSpec("A", spec.trend, spec.seasonal, spec.m)
        if x0 is None:
            x0 = fit_ets(self.y, self.spec, method="mle").x0
        self.x0 = x0
        self.ybar = float(np.mean(np.abs(self.y))) or 1.0
        d = np.diff(self.y)
        self.sy = float(np.std(d)) if len(d) > 1 and np.std(d) > 0 else 1.0
        self.names = list(self.spec.param_names) + ["sigma", "tau", "nu"]

    # ---------------------------------------------------------- transformations
    def to_params(self, z):
        k = len(self.spec.param_names)
        th = {}
        for i, n in enumerate(self.spec.param_names):
            th[n] = PHI_LO + (PHI_HI - PHI_LO) * expit(z[i]) if n == "phi" else expit(z[i])
        sigma, tau, nu = np.exp(z[k]), expit(z[k + 1]), 2.0 + np.exp(z[k + 2])
        return th, sigma, tau, nu

    def log_jacobian(self, z):
        k = len(self.spec.param_names)
        lj = 0.0
        for i in range(k):
            p = expit(z[i])
            lj += np.log(p * (1 - p))
        lj += z[k]                                   # sigma = exp(z)
        p = expit(z[k + 1])
        lj += np.log(p * (1 - p))                    # tau
        lj += z[k + 2]                               # nu - 2 = exp(z)
        return lj

    def log_prior(self, sigma, nu):
        lp = -np.log1p((sigma / self.sy) ** 2)        # demi-Cauchy(0, s_y) (à constante près)
        v = nu - 2.0
        lp += np.log(v) - 0.1 * v                     # Gamma(2, taux 0.1)
        return lp

    def log_lik(self, th, sigma, tau, nu, return_filter=False):
        p = ETSParams(alpha=th["alpha"], beta=th.get("beta", 0.0), gamma=th.get("gamma", 0.0),
                      phi=th.get("phi", 1.0))
        fr = ets_filter(self.spec, p, self.x0, self.y)
        if not fr.valid or not np.all(np.isfinite(fr.mu)):
            return (-np.inf, None) if return_filter else -np.inf
        s = sigma * (np.abs(fr.mu) / self.ybar) ** tau + 1e-12
        u = fr.e / s
        ll = (len(u) * (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi))
              - np.sum(np.log(s)) - (nu + 1) / 2 * np.sum(np.log1p(u ** 2 / nu)))
        return (ll, fr) if return_filter else ll

    def log_post(self, z):
        th, sigma, tau, nu = self.to_params(z)
        ll = self.log_lik(th, sigma, tau, nu)
        if not np.isfinite(ll):
            return -np.inf
        return ll + self.log_prior(sigma, nu) + self.log_jacobian(z)

    # ---------------------------------------------------------- MCMC
    def z_start(self):
        f = fit_ets(self.y, self.spec, method="mle")
        z = []
        for n in self.spec.param_names:
            v = getattr(f.params, n)
            if n == "phi":
                v = (np.clip(v, PHI_LO + 1e-3, PHI_HI - 1e-3) - PHI_LO) / (PHI_HI - PHI_LO)
            z.append(logit(np.clip(v, 1e-3, 1 - 1e-3)))
        z += [np.log(np.sqrt(f.sigma2)), 0.0, np.log(8.0)]
        return np.array(z)

    def sample(self, n_iter=4000, burn=2000, chains=4, thin=5, seed=0):
        rng = np.random.default_rng(seed)
        z0 = self.z_start()
        d = len(z0)
        draws, acc = [], []
        for c in range(chains):
            z = z0 + rng.normal(0, 0.3, d)
            lp = self.log_post(z)
            tries = 0
            while not np.isfinite(lp) and tries < 50:
                z = z0 + rng.normal(0, 0.1, d)
                lp = self.log_post(z)
                tries += 1
            cov = np.eye(d) * 0.05
            hist, keep, a = [], [], 0
            for it in range(n_iter):
                prop = z + rng.multivariate_normal(np.zeros(d), cov * 2.38 ** 2 / d)
                lpp = self.log_post(prop)
                if np.log(rng.random()) < lpp - lp:
                    z, lp = prop, lpp
                    a += it >= burn
                hist.append(z.copy())
                if it < burn and it >= 200 and it % 100 == 0:          # adaptation (Haario)
                    H = np.array(hist[it // 2:])
                    cov = np.cov(H.T) + 1e-6 * np.eye(d)
                if it >= burn and (it - burn) % thin == 0:
                    keep.append(z.copy())
            draws.append(np.array(keep))
            acc.append(a / (n_iter - burn))
        self.z_draws = np.array(draws)                     # chains x draws x d
        self.acceptance = np.array(acc)
        return self

    def param_draws(self):
        C, N, d = self.z_draws.shape
        out = np.empty((C, N, len(self.names)))
        for c in range(C):
            for i in range(N):
                th, s, t, nu = self.to_params(self.z_draws[c, i])
                out[c, i] = [th[n] for n in self.spec.param_names] + [s, t, nu]
        return out

    def diagnostics(self):
        P = self.param_draws()
        return {n: {"mean": float(P[..., j].mean()), "q025": float(np.quantile(P[..., j], 0.025)),
                    "q975": float(np.quantile(P[..., j], 0.975)), "rhat": rhat(P[..., j]),
                    "ess": ess(P[..., j])} for j, n in enumerate(self.names)}

    # ---------------------------------------------------------- prévision
    def predictive_paths(self, H, n_draws=400, per_draw=10, seed=0):
        """Trajectoires de la loi prédictive a posteriori (incertitude sur theta, sigma, tau, nu)."""
        rng = np.random.default_rng(seed)
        Z = self.z_draws.reshape(-1, self.z_draws.shape[-1])
        idx = rng.choice(len(Z), size=min(n_draws, len(Z)), replace=False)
        paths = []
        for i in idx:
            th, sigma, tau, nu = self.to_params(Z[i])
            ll, fr = self.log_lik(th, sigma, tau, nu, return_filter=True)
            if fr is None:
                continue
            p = ETSParams(alpha=th["alpha"], beta=th.get("beta", 0.0), gamma=th.get("gamma", 0.0),
                          phi=th.get("phi", 1.0))
            for _ in range(per_draw):
                st = fr.states[-1].copy()
                path = np.empty(H)
                for h in range(H):
                    mu = one_step_mean(self.spec, p, st)
                    e = sigma * (abs(mu) / self.ybar) ** tau * rng.standard_t(nu)
                    path[h] = mu + e
                    st = update_state(self.spec, p, st, e)
                paths.append(path)
        return np.array(paths)


def rhat(x):
    """R-hat « split » (Gelman et al., BDA3) ; x : chaînes x tirages."""
    C, N = x.shape
    h = N // 2
    s = np.vstack([x[:, :h], x[:, h:2 * h]])
    m, n = s.shape
    W = s.var(axis=1, ddof=1).mean()
    B = n * s.mean(axis=1).var(ddof=1)
    var = (n - 1) / n * W + B / n
    return float(np.sqrt(var / W)) if W > 0 else np.nan


def ess(x):
    """Taille d'échantillon effective (autocorrélations moyennées, troncature de Geyer simplifiée)."""
    C, N = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    var = xc.var()
    if var == 0:
        return np.nan
    rho_sum = 0.0
    for lag in range(1, N // 2):
        r = np.mean([np.mean(xc[c, :-lag] * xc[c, lag:]) for c in range(C)]) / var
        if r < 0.05:
            break
        rho_sum += r
    return float(C * N / (1 + 2 * rho_sum))


def task_bayes(s, best, n_iter=4000, burn=2000, seed=0):
    """Couverture et MSIS : ETS gaussien à theta fixé contre ETS bayésien de Student."""
    from .limits import interval_score, mase_scale
    from .spec import parse_spec
    spec = parse_spec(best, s.m)
    bm = BayesETS(s.y_train, spec).sample(n_iter=n_iter, burn=burn, seed=seed)
    P = bm.predictive_paths(s.h, seed=seed)
    lo, hi = np.nanquantile(P, [0.025, 0.975], axis=0)
    sc = mase_scale(s.y_train, s.m)
    dg = bm.diagnostics()
    row = {"id": s.id, "category": s.category, "model": best,
           "bayes:coverage": float(100 * np.mean((s.y_test >= lo) & (s.y_test <= hi))),
           "bayes:msis": float(np.mean(interval_score(s.y_test, lo, hi)) / sc),
           "bayes:width": float(np.mean(hi - lo) / sc),
           "bayes:mase": float(np.mean(np.abs(s.y_test - np.nanmedian(P, 0))) / sc),
           "acceptance": float(bm.acceptance.mean()),
           "rhat_max": float(np.nanmax([v["rhat"] for v in dg.values()])),
           "ess_min": float(np.nanmin([v["ess"] for v in dg.values()]))}
    for n in ("tau", "nu", "alpha"):
        row[f"post:{n}"] = dg[n]["mean"]
        row[f"post:{n}:q025"] = dg[n]["q025"]
        row[f"post:{n}:q975"] = dg[n]["q975"]
    return row
