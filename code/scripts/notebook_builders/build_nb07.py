import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbtools import SETUP, build

C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r'''
# 07 — Utilisations du modèle ETS au-delà de la prévision

Le papier n'utilise l'ETS que pour **prévoir**. Or un modèle espace d'état fournit bien plus que la prévision : un **filtre** (les états), des **innovations** (l'écart du jour à ce qui était attendu) et un **simulateur** (les trajectoires). Ce notebook évalue cinq usages, en s'appuyant sur les cours AST4 (filtrage, interpolation) et AST5 (ruptures, anomalies) et sur le TP3.

| § | Usage | Ce que l'ETS apporte | Concurrents |
|---|---|---|---|
| 0 | Filtrage et lissage | filtre linéaire récursif, réponse en fréquence fermée | moyenne mobile, filtre médian |
| 1 | Décomposition et imputation | états $\ell_t,b_t,s_t$ ; filtre qui saute les trous | STL ; interpolation linéaire ; AR (AST4, algo. 2) |
| 2 | Détection d'anomalies | innovations normalisées $z_t$, filtre robuste | Med-Mad, STL + IQR, matrix profile (TP3) |
| 3 | Ruptures | innovations (CUSUM), coût « ETS par morceaux » dans PELT | PELT L2 et rbf sur la série (AST5) |
| 4 | Scénarios et stocks | GIRF, trajectoires simulées, demande cumulée | approximation normale indépendante |

Les calculs sont dans `code/ets/usage.py`, `code/ets/detection.py` et `code/ets/research.py`, avec un cache dans `results/usage/`. Les figures sont enregistrées dans `rapport/figures/nb07_*.png`.
''')
code(SETUP + r'''
from ets import parse_spec, ETSParams, ETSState
from ets.estimation import fit_ets
from ets.auto import auto_ets
from ets.datasets import load_hospital, load_covid
from ets.m3data import load_m3
from ets.limits import paired_test
''')

# ------------------------------------------------------------------ §0
md(r'''
## 0. L'ETS vu comme un filtre (AST4)

**Objectif.** Interpréter $\alpha$ (et $\beta,\gamma$) en termes de traitement du signal, puis comparer le lissage ETS aux filtres classiques.

**Équations.**
- La prévision à un pas d'un ETS linéaire est un **filtre linéaire causal** de $y$ :
$$\mu_{t+1}=\sum_{j\ge0}k_j\,y_{t-j},\qquad k_j=w'D^jg,\qquad K(\omega)=\sum_j k_j e^{-i\omega j}=w'(I-De^{-i\omega})^{-1}g .$$
- Pour A,N,N : $k_j=\alpha(1-\alpha)^j$ et $|K(\omega)|^2=\dfrac{\alpha^2}{1-2(1-\alpha)\cos\omega+(1-\alpha)^2}$. C'est un **passe-bas** du premier ordre. Sa coupure à $-3$ dB vaut
$$\omega_c=\arccos\!\Big(1-\frac{\alpha^2}{2(1-\alpha)}\Big)\quad(\alpha<2/3).$$
- Retard moyen du filtre : $\sum_j jk_j=(1-\alpha)/\alpha$. Une moyenne mobile causale de longueur $L$ a le même retard si $\alpha=2/(L+1)$ (correspondance classique).
- **Lissage** (non causal) : on moyenne le filtre avant et le filtre arrière, ce dernier appliqué à la série retournée. La phase s'annule alors, comme pour un filtre à phase nulle.

**Protocole (débruitage).**
- Signal $x_t=10\sin(2\pi t/80)+0{,}05t$ plus un bruit $\mathcal N(0,\sigma^2)$, avec $\sigma\in\{1,3\}$, $n=300$, 50 graines (14000 et suivantes). Une variante ajoute 3 % de valeurs aberrantes à $\pm 8\sigma$.
- Méthodes :
  - niveau filtré $\ell_t$ de A,N,N (MV), qui est causal ;
  - lissage ETS avant-arrière ;
  - moyenne mobile centrée de longueur $L$ ;
  - filtre médian de longueur $L$.

  $L$ est choisi **sans oracle** par la règle $\alpha\to L=2/\hat\alpha-1$ (même retard). La sensibilité à $L$ est montrée à part.
- Mesure : RMSE par rapport à $x_t$ (sans les 10 premiers et 10 derniers points).
''')
code(r'''
from ets.irf import frequency_response, smoothing_weights
om = np.linspace(1e-3, np.pi, 600)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for a, c in zip((0.1, 0.3, 0.6), P.PAL):
    K = frequency_response(parse_spec("A,N,N"), ETSParams(a), om)
    ax[0].plot(om / (2 * np.pi), 20 * np.log10(np.abs(K)), color=c, label=f"ETS A,N,N α={a}")
    L = int(round(2 / a - 1))
    G = np.abs(np.sin(L * om / 2) / (L * np.sin(om / 2)))
    ax[0].plot(om / (2 * np.pi), 20 * np.log10(G + 1e-6), color=c, ls=":", label=f"moyenne mobile L={L} (même retard)")
    wc = np.arccos(1 - a ** 2 / (2 * (1 - a))) if a < 2 / 3 else np.nan
    ax[0].axvline(wc / (2 * np.pi), color=c, lw=0.6, ls="--")
ax[0].axhline(-3, color=P.INK2, lw=0.8)
ax[0].set(title="Gain |K(ω)| (dB) ; tirets : coupure −3 dB théorique", xlabel="fréquence (cycles / pas)", ylabel="dB", ylim=(-40, 2)); ax[0].legend(fontsize=7)
for a, c in zip((0.1, 0.3, 0.6), P.PAL):
    K = frequency_response(parse_spec("A,N,N"), ETSParams(a), om)
    ax[1].plot(om / (2 * np.pi), -np.unwrap(np.angle(K)) / om, color=c, label=f"α={a} (retard à ω→0 : {(1 - a) / a:.1f})")
ax[1].set(title="Retard de groupe approché −φ(ω)/ω (pas)", xlabel="fréquence (cycles / pas)", ylabel="pas"); ax[1].legend(fontsize=8)
K = frequency_response(parse_spec("A,N,A", 12), ETSParams(0.1, gamma=0.3), om)
ax[2].plot(om / (2 * np.pi), np.abs(K), color=P.BLUE)
for k in range(1, 7):
    ax[2].axvline(k / 12, color=P.ORANGE, lw=0.6, ls=":")
ax[2].set(title="A,N,A (m=12, α=0.1, γ=0.3) : gain ≈ 1 aux fréquences saisonnières k/12", xlabel="fréquence (cycles / pas)", ylabel="|K|")
save(fig, "nb07_reponse_frequence"); plt.show()
# contrôle : coupure théorique = coupure numérique
a = 0.3; K = np.abs(frequency_response(parse_spec("A,N,N"), ETSParams(a), om))
print(f"α = {a} : coupure −3 dB numérique {om[np.argmin(np.abs(K ** 2 - 0.5))]:.4f} rad, formule {np.arccos(1 - a ** 2 / (2 * (1 - a))):.4f} rad")
''')
code(r'''
from scipy.ndimage import median_filter, uniform_filter1d
def ets_level_filters(y):
    f = fit_ets(y, parse_spec("A,N,N"), method="mle")
    fwd = np.array([s.l for s in f.filter.states])[1:]
    fb = fit_ets(y[::-1], parse_spec("A,N,N"), method="mle")
    bwd = np.array([s.l for s in fb.filter.states])[1:][::-1]
    return fwd, 0.5 * (fwd + bwd), f.params.alpha
rows, sens = [], []
for sig in (1.0, 3.0):
    for outl in (False, True):
        for i in range(50):
            rng = np.random.default_rng(14000 + i)
            t = np.arange(300); x = 10 * np.sin(2 * np.pi * t / 80) + 0.05 * t
            y = x + rng.normal(0, sig, 300)
            if outl:
                idx = rng.choice(300, 9, replace=False); y[idx] += rng.choice([-1, 1], 9) * 8 * sig
            fwd, fb, a = ets_level_filters(y)
            L = max(3, int(round(2 / max(a, 1e-3) - 1)) | 1)
            est = {"ETS filtré (causal)": fwd, "ETS avant-arrière": fb,
                   "moyenne mobile centrée": uniform_filter1d(y, L, mode="nearest"), "filtre médian": median_filter(y, L, mode="nearest")}
            for k, v in est.items():
                rows.append({"σ": sig, "aberrantes": outl, "seed": i, "méthode": k, "RMSE": np.sqrt(np.mean((v - x)[10:-10] ** 2)), "L": L, "α": a})
            if not outl and i < 20:
                for LL in range(3, 41, 2):
                    sens.append({"σ": sig, "L": LL, "MM": np.sqrt(np.mean((uniform_filter1d(y, LL, mode="nearest") - x)[10:-10] ** 2)),
                                 "méd": np.sqrt(np.mean((median_filter(y, LL, mode="nearest") - x)[10:-10] ** 2)),
                                 "fb": np.sqrt(np.mean((fb - x)[10:-10] ** 2))})
D0 = pd.DataFrame(rows)
display(D0.groupby(["σ", "aberrantes", "méthode"])["RMSE"].mean().unstack().round(3))
print("α̂ médian :", D0.groupby("σ")["α"].median().round(3).to_dict(), " ; L médian :", D0.groupby("σ")["L"].median().to_dict())
for (sig, o), g in D0.groupby(["σ", "aberrantes"]):
    a_ = g[g.méthode == "ETS avant-arrière"].set_index("seed")["RMSE"]
    for other in ("ETS filtré (causal)", "moyenne mobile centrée", "filtre médian"):
        print(f"σ={sig} aberrantes={o}: avant-arrière vs {other:22s} p = {paired_test(a_, g[g.méthode == other].set_index('seed')['RMSE']):.2g}")
''')
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
rng = np.random.default_rng(14000); t = np.arange(300); x = 10 * np.sin(2 * np.pi * t / 80) + 0.05 * t
y = x + rng.normal(0, 3, 300); fwd, fb, a = ets_level_filters(y)
ax[0].plot(t, y, color=P.INK2, lw=0.6, label="observé (σ = 3)"); ax[0].plot(t, x, color=P.INK, lw=2, label="signal vrai")
ax[0].plot(t, fwd, color=P.BLUE, label=f"ETS filtré (α̂={a:.2f}) : en retard"); ax[0].plot(t, fb, color=P.ORANGE, lw=2, label="ETS avant-arrière : retard annulé")
ax[0].set(title="Débruitage : filtre causal contre lissage", xlabel="t"); ax[0].legend(fontsize=8)
S0 = pd.DataFrame(sens).groupby(["σ", "L"]).mean().reset_index()
for sig, c in zip((1.0, 3.0), (P.BLUE, P.ORANGE)):
    g = S0[S0["σ"] == sig]
    ax[1].plot(g.L, g.MM, color=c, label=f"moyenne mobile, σ={sig}"); ax[1].plot(g.L, g["méd"], color=c, ls=":", label=f"médian, σ={sig}")
    ax[1].axhline(g.fb.mean(), color=c, ls="--", lw=1, label=f"ETS avant-arrière (α par MV), σ={sig}")
ax[1].set(title="Sensibilité à la longueur L (20 graines) : l'ETS choisit seul son lissage", xlabel="L", ylabel="RMSE"); ax[1].legend(fontsize=7)
save(fig, "nb07_lissage"); plt.show()
''')
md(r'''
### Conclusion du §0
- **L'ETS est un passe-bas du premier ordre** : la coupure −3 dB numérique (0,363 rad pour α = 0,3) coïncide avec la formule (0,361). A,N,A laisse passer les fréquences saisonnières $k/m$ avec un gain ≈ 1 : la saison est suivie, pas lissée.
- **Le lissage avant-arrière** annule le retard du filtre causal ($(1-\alpha)/\alpha$ pas) : il est toujours meilleur que le niveau filtré ($p<10^{-14}$ dans les 4 configurations, par exemple RMSE 1,44 contre 1,72 pour σ = 3).
- **Face aux filtres classiques.**
  - À σ = 3, l'ETS avant-arrière égale la meilleure moyenne mobile (1,436 contre 1,433, $p=0{,}53$), sans avoir à choisir $L$ : $\alpha$ est estimé par MV.
  - À σ = 1, la moyenne mobile est meilleure (0,58 contre 0,78) : le MV choisit un grand $\hat\alpha=0{,}68$, qui suit le bruit. Ce n'est pas le critère de débruitage optimal, puisque le MV minimise l'erreur de **prévision**.
  - Avec des valeurs aberrantes, le **filtre médian** gagne nettement (1,60 contre 1,92 à σ = 3) : le filtre linéaire de l'ETS n'est pas robuste, ce qui motive le filtre de Huber du §2.
''')

# ------------------------------------------------------------------ §1
md(r'''
## 1. Décomposition et imputation

### 1a. Décomposition par les états
- Les états filtrés $\ell_t$, $b_t$ et $s_t$ forment une **décomposition causale** : tendance, pente et saison, mises à jour en ligne.
- STL (Cleveland et al. 1990) est une décomposition **non causale** par loess itérés, avec des pondérations robustes.
- On compare les deux sur une série mensuelle M3 et sur une série d'hospital, et on mesure la corrélation des composantes saisonnières.

### 1b. Imputation (AST4)
**Méthodes.**
- **ETS avant-arrière.**
  - Filtre avec trous : quand $y_t$ manque, on fait $e_t=0$, donc $x_t=f(x_{t-1})$, la prévision pure.
  - On fait de même sur la série retournée, avec le même modèle réestimé.
  - On combine les deux par des poids linéaires dans le trou : le bord le plus proche compte davantage.
- **Interpolation AR** (AST4, algorithme 2 ; Janssen, Veldhuis & Vries 1986).
  - On cherche $\hat x_M=\arg\min_{x_M}\|A\,x\|^2$, où $A$ est la matrice de convolution du filtre d'erreur de prédiction $(1,-a_1,\dots,-a_p)$.
  - Cela revient à un système linéaire en les valeurs manquantes (résolu par Toeplitz).
  - On alterne 3 fois avec la réestimation des $a_i$ ; l'ordre $p$ est choisi par AIC.
- **Linéaire** ; **STL + linéaire** : interpolation de la série désaisonnalisée, puis on rajoute la saison.

**Protocole.**
- 40 séries hospital et 40 séries M3 mensuelles, apprentissage et test réunis.
- Trous aléatoires, hors des 6 premiers et 6 derniers points, selon trois configurations : 10 % de trous isolés ; 10 % en blocs de 6 ; 20 % en blocs de 12.
- Graines 12000 et suivantes.
- Mesure : MAE sur les valeurs masquées, divisée par l'échelle du MASE.
''')
code(r'''
from ets.usage import decompose
from statsmodels.tsa.seasonal import STL
s_m3 = [s for s in load_m3(["monthly"]) if s.n >= 100][0]
s_h = load_hospital()[0]
fig, axs = plt.subplots(3, 2, figsize=(15, 8), sharex="col")
for j, s in enumerate((s_m3, s_h)):
    y = s.y_train
    f = fit_ets(y, parse_spec("A,A,A" if j == 0 else "A,N,A", 12), method="mle")
    dec = decompose(f); st = STL(y, period=12, robust=True).fit()
    t = np.arange(len(y))
    axs[0, j].plot(t, y, color=P.INK2, lw=0.8, label="y"); axs[0, j].plot(t, dec["level"][1:], color=P.ORANGE, label="ℓ_t (ETS, causal)")
    axs[0, j].plot(t, st.trend, color=P.BLUE, label="tendance STL"); axs[0, j].legend(fontsize=7); axs[0, j].set(title=f"{s.category} {s.id} — {f.spec.name}")
    axs[1, j].plot(t, dec["season"][1:], color=P.ORANGE, label="s_t (ETS)"); axs[1, j].plot(t, st.seasonal, color=P.BLUE, label="saison STL")
    axs[1, j].legend(fontsize=7); axs[1, j].set(title=f"saison : corrélation ETS / STL = {np.corrcoef(dec['season'][1:], st.seasonal)[0, 1]:.2f}")
    axs[2, j].plot(t, f.residuals, color=P.ORANGE, lw=0.8, label="innovations ETS"); axs[2, j].plot(t, st.resid, color=P.BLUE, lw=0.8, label="reste STL")
    axs[2, j].legend(fontsize=7); axs[2, j].set(title="résidus", xlabel="t")
save(fig, "nb07_decomposition"); plt.show()
''')
code(r'''
IM = pd.DataFrame(frame("impute"))
IM["config"] = IM.apply(lambda r: f"{int(100 * r.frac)} % en blocs de {int(r.length)}", axis=1)
meth = ["linéaire", "STL + linéaire", "AR (AST4)", "ETS avant-arrière"]
tab = IM.groupby(["category", "config"])[meth].median()
display(tab.round(3))
print("Échecs :", {m_: int(IM[f"{m_}:error"].notna().sum()) if f"{m_}:error" in IM else 0 for m_ in meth})
for (cat, cf), g in IM.groupby(["category", "config"]):
    print(f"{cat:9s} {cf:22s} ETS vs linéaire p = {paired_test(g['ETS avant-arrière'], g['linéaire']):.2g} ; "
          f"ETS vs AR p = {paired_test(g['ETS avant-arrière'], g['AR (AST4)']):.2g} ; ETS vs STL p = {paired_test(g['ETS avant-arrière'], g['STL + linéaire']):.2g}")
fig, axs = plt.subplots(1, 2, figsize=(15, 4.2))
for a_, (cat, g) in zip(axs, IM.groupby("category")):
    cfgs = sorted(g.config.unique())
    for k, (m_, c) in enumerate(zip(meth, P.PAL)):
        med = [g[g.config == cf][m_].median() for cf in cfgs]
        ci = [bootstrap_ci(g[g.config == cf][m_].dropna(), np.median) for cf in cfgs]
        a_.bar(np.arange(len(cfgs)) + (k - 1.5) * 0.2, med, 0.2, color=c, label=m_,
               yerr=[[m - c_[1] for m, c_ in zip(med, ci)], [c_[2] - m for m, c_ in zip(med, ci)]], capsize=2)
    a_.set_xticks(range(len(cfgs)), cfgs); a_.set(title=f"Imputation — {cat} (médiane, IC95)", ylabel="MAE / échelle MASE"); a_.legend(fontsize=7)
save(fig, "nb07_imputation"); plt.show()
''')
code(r'''
# Illustration : un trou de 12 points sur une série d'hospital
from ets.usage import impute_ets, impute_ar, _linear_fill
s = load_hospital()[3]; y = np.r_[s.y_train, s.y_test]; yn = y.copy(); g0 = len(y) - 30; yn[g0:g0 + 12] = np.nan
fig, ax = plt.subplots(figsize=(13, 3.8)); t = np.arange(len(y))
ax.plot(t, yn, color=P.INK, label="observé"); ax.plot(t[g0:g0 + 12], y[g0:g0 + 12], "o", color=P.INK, mfc="none", label="valeurs masquées")
for lab_, v, c in (("linéaire", _linear_fill(yn), P.INK2), ("AR (AST4)", impute_ar(yn)[0], P.VIOLET), ("ETS avant-arrière", impute_ets(yn, 12)[0], P.ORANGE)):
    ax.plot(t[g0 - 1:g0 + 13], v[g0 - 1:g0 + 13], color=c, lw=2, label=lab_)
ax.set(title=f"Trou de 12 mois sur hospital {s.id}", xlabel="mois", xlim=(g0 - 40, len(y))); ax.legend(fontsize=8)
save(fig, "nb07_imputation_exemple"); plt.show()
''')
md(r'''
### Conclusion du §1
- **Décomposition.** Les saisons ETS et STL sont corrélées (0,77 sur M3 N1679, 0,52 sur hospital HT1) mais pas identiques : la saison ETS est mise à jour à chaque pas (γ), alors que STL la lisse par loess sur toute la série. $\ell_t$ est en retard sur la tendance STL, puisqu'il est causal. L'ETS fournit une décomposition **en ligne**, STL une décomposition **a posteriori** plus lisse.
- **Imputation** (80 séries × 3 configurations, aucun échec). **L'ETS avant-arrière est le meilleur dans les 6 configurations**, avec des tests appariés tous significatifs contre les trois concurrents ($p\le0{,}012$).
  - Par exemple, hospital avec des blocs de 6 : 0,695 contre 0,785 (AR), 0,836 (linéaire) et 0,896 (STL) ; M3 mensuelles avec des blocs de 12 : 0,631 contre 0,708 à 0,755.
  - Le gain est le plus net sur les **trous longs**, où le modèle prolonge la saison et la tendance. L'interpolation linéaire les ignore.
- **L'interpolation AR (AST4)** est la moins bonne sur les trous isolés (0,93 sur hospital). Un AR d'ordre faible ajusté sur une série non stationnaire et saisonnière extrapole mal ; elle reste meilleure que le linéaire sur les blocs.
- **Limite.** Le filtre avant et le filtre arrière sont combinés par des poids heuristiques, et non par un vrai lisseur. Avec une seule source d'erreur, le lisseur exact demanderait d'estimer les innovations manquantes conjointement.
''')

# ------------------------------------------------------------------ §2
md(r'''
## 2. Détection d'anomalies (AST5, TP3)

**Principe.** Sous le modèle, $z_t=(y_t-\mu_{t\mid t-1})/(\hat\sigma\,k(x_{t-1}))\sim\mathcal N(0,1)$. Une anomalie est une **innovation improbable**, et le score est $|z_t|$ (Brutlag 2000, pour Holt-Winters en supervision de réseaux).

**Le piège du filtre classique.** Une valeur aberrante **entre dans l'état** (via $g\,e_t$). La prévision suivante est faussée, ce qui crée de fausses alarmes après elle et masque les anomalies proches.

**Filtre robuste** (Gelper, Fried & Croux 2010). On met l'état à jour avec une innovation tronquée par la fonction de Huber,
$$e^{*}_t=\hat\sigma_t\,\psi_k(e_t/\hat\sigma_t),\qquad \psi_k(u)=\max(-k,\min(k,u)),\quad k=3 .$$

**Concurrents.**
- **Med-Mad** (TP3) : $|y_t-\mathrm{med}_{w}|/(1{,}4826\,\mathrm{MAD}_w)$, sur une fenêtre centrée de 12 points.
- **STL + IQR** : écart du reste de STL aux quartiles, divisé par l'IQR.
- **Matrix profile** (Yeh et al. 2016) : distance au plus proche voisin de chaque sous-séquence de longueur $L$ normalisée en z, ce qui fait ressortir les *discords*.

**Protocole.**
- 60 séries hospital et 60 séries M3 mensuelles (graines 13000 et suivantes).
- On injecte 3 pics de $\pm5$ écarts-types des différences et un bloc de 4 points décalés de $\pm2{,}5$.
- L'ETS est choisi automatiquement sur toute la série contaminée : c'est le cas réaliste, la contamination biaise aussi l'estimation.

**Mesures.**
- **AP** (précision moyenne, indépendante du seuil) et **meilleur F1** sur les seuils (borne optimiste).
- **F1 au seuil a priori** ($|z|>3{,}5$ pour ETS et Med-Mad, $>3$ pour STL, quantile 95 % pour le matrix profile), avec une tolérance de ±1 point.
''')
code(r'''
AN = pd.DataFrame(frame("anomaly"))
# la longueur L du matrix profile dépend de n (L = n/10 borné à [4, 12]) : on regroupe ses colonnes
for suf in (":AP", ":bestF1", ":F1@seuil"):
    mp = [c for c in AN.columns if c.startswith("matrix profile (L=") and c.endswith(suf)]
    AN["matrix profile (L ≈ n/10)" + suf] = AN[mp].bfill(axis=1).iloc[:, 0]
    AN = AN.drop(columns=mp)
meths = [c[:-3] for c in AN.columns if c.endswith(":AP")]
rows = []
for cat, g in list(AN.groupby("category")) + [("toutes", AN)]:
    for m_ in meths:
        v, lo, hi = bootstrap_ci(g[f"{m_}:AP"], np.mean)
        rows.append({"données": cat, "méthode": m_, "AP moy.": v, "IC95 AP": f"[{lo:.2f}, {hi:.2f}]",
                     "meilleur F1": g[f"{m_}:bestF1"].mean(), "F1 au seuil a priori": g[f"{m_}:F1@seuil"].mean()})
T2 = pd.DataFrame(rows); display(T2)
ref = "ETS robuste (Huber, k=3)"
for m_ in meths:
    if m_ != ref:
        print(f"AP {ref} vs {m_:24s}: p = {paired_test(AN[f'{ref}:AP'], AN[f'{m_}:AP']):.2g}")
fig, ax = plt.subplots(figsize=(11, 4))
for k, (cat, g) in enumerate(AN.groupby("category")):
    ax.boxplot([g[f"{m_}:AP"] for m_ in meths], positions=np.arange(len(meths)) * 3 + k, widths=0.8, showfliers=False,
               patch_artist=True, boxprops=dict(facecolor=(P.BLUE, P.ORANGE)[k], alpha=0.6))
    ax.plot([], [], color=(P.BLUE, P.ORANGE)[k], lw=8, label=cat)
ax.set_xticks(np.arange(len(meths)) * 3 + 0.5, meths, rotation=15, fontsize=8); ax.set(title="Précision moyenne (AP) par série", ylabel="AP"); ax.legend()
save(fig, "nb07_anomalies_ap"); plt.show()
''')
code(r'''
# Illustration : effet de contamination du filtre classique contre le filtre robuste
from ets.detection import online_innovations
s = load_hospital()[5]; y0 = np.r_[s.y_train, s.y_test]
y, lab = Rs.inject_anomalies(y0, np.random.default_rng(13005))
sc, model, start = Rs.anomaly_scores(y, s.m, len(y))
fit = auto_ets(y, m=12).best if model != "x" else None
z, mu, _ = online_innovations(y, fit, start); zr, mur, _ = online_innovations(y, fit, start, k_robust=3.0)
fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True); t = np.arange(len(y))
ax[0].plot(t, y, color=P.INK, lw=1, label="série contaminée"); ax[0].plot(t[lab], y[lab], "o", color=P.PINK, label="anomalies injectées")
ax[0].plot(t, mu, color=P.BLUE, lw=1, label="prévision à 1 pas, filtre classique"); ax[0].plot(t, mur, color=P.ORANGE, lw=1, label="filtre robuste (Huber)")
ax[0].set(title=f"hospital {s.id} — {model}"); ax[0].legend(fontsize=7, ncol=2)
ax[1].plot(t, np.abs(z), color=P.BLUE, label="|z| classique"); ax[1].plot(t, np.abs(zr), color=P.ORANGE, label="|z| robuste")
ax[1].axhline(3.5, color=P.INK, ls="--", lw=0.8); ax[1].plot(t[lab], np.full(lab.sum(), 0.2), "|", color=P.PINK, ms=12); ax[1].legend(fontsize=8)
ax[1].set(ylabel="|z_t|")
for (k, v), c in zip([(k, v) for k, v in sc.items() if "ETS" not in k], (P.AQUA, P.VIOLET, P.INK2)):
    ax[2].plot(t, v / np.nanmax(v), color=c, lw=1, label=k)
ax[2].plot(t[lab], np.full(lab.sum(), 0.02), "|", color=P.PINK, ms=12); ax[2].set(ylabel="score normalisé", xlabel="t"); ax[2].legend(fontsize=8)
save(fig, "nb07_anomalies_exemple"); plt.show()
''')
code(r'''
# Données réelles sans injection : jours atypiques de NYC taxi (étiquettes = calendrier, nb04)
N = Rs.get("nyc_ext")["nyc"]
y = N["y"]; dates = N["dates"]; ev = np.isin(dates.normalize(), pd.to_datetime(list(N["events"].keys())))
fit = auto_ets(y[:120], m=7).best
from ets.detection import best_f1_threshold, med_mad_scores, stl_scores
zc, _, _ = online_innovations(y, fit, 14); zr, _, _ = online_innovations(y, fit, 14, k_robust=3.0)
S = {"ETS (filtre classique)": np.abs(zc), "ETS robuste (Huber, k=3)": np.abs(zr), "Med-Mad (fenêtre 12)": med_mad_scores(y, 12), "STL + IQR": stl_scores(y, 7)}
rows = []
for k, v in S.items():
    v = np.asarray(v, float).copy(); v[:14] = np.nan
    f1, ap = best_f1_threshold(v, ev & (np.arange(len(y)) >= 14))
    top = np.argsort(-np.nan_to_num(v))[:8]
    rows.append({"méthode": k, "AP": ap, "meilleur F1": f1, "jours atypiques dans le top 8": int(ev[top].sum())})
display(pd.DataFrame(rows))
print(f"{int(ev.sum())} jours atypiques sur {len(y)} ; ETS(m=7) = {fit.spec.name}")
fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(dates, np.abs(zr), color=P.ORANGE, lw=1, label="|z| robuste"); ax.plot(dates[ev], np.abs(zr)[ev], "o", color=P.PINK, label="jours atypiques (calendrier)")
ax.axhline(3.5, color=P.INK, ls="--", lw=0.8); ax.set(title="NYC taxi (jour) : innovations ETS robustes et jours atypiques", ylabel="|z|"); ax.legend(fontsize=8)
save(fig, "nb07_anomalies_nyc"); plt.show()
''')
md(r'''
### Conclusion du §2
- **Anomalies injectées** (120 séries).
  - L'ETS robuste (AP 0,734) est au niveau de STL + IQR (0,738, $p=0{,}65$) et meilleur que Med-Mad (0,611) et que le matrix profile (0,131).
  - Le filtre de Huber améliore significativement le filtre classique ($p=2\times10^{-7}$), mais le gain moyen est faible (0,724 → 0,734).
  - Le **seuil a priori** $|z|>3{,}5$ donne un F1 de seulement 0,40, contre 0,74 au meilleur seuil. Les innovations ont des queues plus épaisses que la loi normale (cf. nb05 §2b), donc le seuil gaussien produit trop d'alarmes : il faudrait calibrer le seuil sur les queues observées.
- **Matrix profile** : quasi inutile ici. Il détecte des **sous-séquences** atypiques (discords), pas des **points** atypiques sur des séries de 50 à 150 points.
- **NYC taxi, jours atypiques réels** : c'est là que le **filtre robuste** fait la différence. AP de 0,64 contre 0,37 pour le filtre classique : le blizzard de deux jours contamine l'état du filtre classique, qui rate alors le second jour.
- **Limite.** Les anomalies injectées sont simples (pics et un bloc). Le choix du modèle sur la série contaminée biaise aussi l'estimation, ce qui est un cas réaliste mais pessimiste.
''')

# ------------------------------------------------------------------ §3
md(r'''
## 3. Détection de ruptures (AST5)

**Formulation hors ligne** (Truong, Oudre & Vayatis 2020) :
$$\hat{\mathcal T}=\arg\min_{\mathcal T}\sum_{k=0}^{|\mathcal T|}c\big(y_{t_k:t_{k+1}}\big)+\mathrm{pen}\,|\mathcal T| ,$$
résolu exactement par **PELT** (Killick, Fearnhead & Eckley 2012).

**Coûts testés.**
- **L2 sur la série** : $c=\sum(y_t-\bar y)^2$. Il est adapté aux sauts de **moyenne**.
- **rbf sur la série** : un coût à noyau, qui détecte tout changement de loi.
- **L2 et normal sur les innovations ETS** : on blanchit d'abord la série par un ETS ajusté globalement.
- **Coût ETS, « ETS par morceaux »** : $c(y_{a:b})=\tfrac{n}{2}\log\hat\sigma^2_{a:b}$, avec un A,N,N **réestimé par MV sur chaque segment**. Il est adapté aux changements de **dynamique** ($\alpha$, $\sigma$). Il est implémenté comme un `BaseCost` de `ruptures`, avec une taille minimale de 12.
- **CUSUM en ligne** sur les innovations d'un ETS estimé sur les 40 premiers points (nb06).

**Pénalités.** BIC : $2\hat s^2\log n$ pour L2, $3\log n$ pour le coût ETS, qui compte 3 paramètres par segment ($\alpha,\ell_0,\sigma$).

**Protocole.**
- Deux familles de 50 séries ($n=300$, de 1 à 3 ruptures espacées d'au moins 40 points, graines 11000 et suivantes) :
  - `mean` : bruit iid autour d'une moyenne constante par morceaux ;
  - `dynamics` : niveau local A,N,N dont $(\alpha,\sigma)$ alterne entre $(0{,}05;1)$ et $(0{,}6;2{,}5)$. La moyenne ne saute pas, c'est la **dynamique** qui change.
- Mesures : F1 avec une tolérance de ±10 points, précision, rappel, nombre de ruptures prédites, retard.
''')
code(r'''
CP = pd.DataFrame(frame("changepoint"))
meths = [c[:-3] for c in CP.columns if c.endswith(":f1")]
rows = []
for fam, g in CP.groupby("family"):
    for m_ in meths:
        v, lo, hi = bootstrap_ci(g[f"{m_}:f1"], np.mean)
        rows.append({"famille": fam, "méthode": m_, "F1": v, "IC95": f"[{lo:.2f}, {hi:.2f}]", "précision": g[f"{m_}:precision"].mean(),
                     "rappel": g[f"{m_}:recall"].mean(), "ruptures prédites / vraies": g[f"{m_}:n_pred"].sum() / g["n_cp"].sum(),
                     "retard moyen": g[f"{m_}:delay"].mean()})
T3 = pd.DataFrame(rows); display(T3)
for fam, g in CP.groupby("family"):
    print(fam, ": coût ETS vs L2 (série) p =", f"{paired_test(g['PELT coût ETS (ETS par morceaux):f1'], g['PELT L2 (série):f1']):.2g}",
          "; vs rbf p =", f"{paired_test(g['PELT coût ETS (ETS par morceaux):f1'], g['PELT rbf (série):f1']):.2g}")
fig, ax = plt.subplots(figsize=(11, 4))
piv = T3.pivot(index="méthode", columns="famille", values="F1").loc[meths]
piv.plot.barh(ax=ax, color=[P.ORANGE, P.BLUE]); ax.set(title="F1 (tolérance ±10) par famille de ruptures", xlabel="F1")
save(fig, "nb07_ruptures_f1"); plt.show()
''')
code(r'''
fig, axs = plt.subplots(2, 1, figsize=(14, 7))
for a_, fam in zip(axs, ("mean", "dynamics")):
    r = [x for x in frame("changepoint") if x["family"] == fam and x["n_cp"] >= 2][0]
    a_.plot(r["y"], color=P.INK, lw=0.9)
    for c in r["cps"]:
        a_.axvline(c, color=P.PINK, lw=3, alpha=0.4)
    for (m_, c), off in zip((("PELT L2 (série)", P.BLUE), ("PELT rbf (série)", P.AQUA), ("PELT coût ETS (ETS par morceaux)", P.ORANGE), ("CUSUM en ligne (innovations)", P.VIOLET)), range(4)):
        yl = a_.get_ylim(); yy = yl[0] + (0.05 + 0.06 * off) * (yl[1] - yl[0])
        a_.plot(r["preds"][m_], np.full(len(r["preds"][m_]), yy), "v", color=c, ms=8, label=m_)
    a_.set(title=f"famille « {fam} » : rose = vraies ruptures"); a_.legend(fontsize=7, loc="upper right")
save(fig, "nb07_ruptures_exemples"); plt.show()
''')
code(r'''
# Données réelles : COVID (rupture de dynamique attendue lors des vagues / confinements)
from ets.detection import pelt
cv = load_covid()
s = max(cv, key=lambda s: s.n); y = np.r_[s.y_train, s.y_test]; ly = np.log1p(np.maximum(y, 0))
bk = {"PELT L2 (série, log)": pelt(ly, "l2"), "PELT coût ETS (log)": pelt(ly, "ets", min_size=14)}
fig, ax = plt.subplots(figsize=(14, 3.8))
ax.plot(ly, color=P.INK, lw=0.9)
for (k, v), c in zip(bk.items(), (P.BLUE, P.ORANGE)):
    for b in v:
        ax.axvline(b, color=c, ls="--", lw=1.2)
    ax.plot([], [], color=c, ls="--", label=f"{k} : {len(v)} ruptures")
ax.set(title=f"COVID {s.id} (log(1+y)) : segmentation", xlabel="jour"); ax.legend(fontsize=8)
save(fig, "nb07_ruptures_covid"); plt.show()
''')
md(r'''
### Conclusion du §3
- **Le bon coût dépend du type de rupture**, comme le prévoit la théorie d'AST5.
  - Sauts de **moyenne** : PELT L2 sur la série est quasi parfait (F1 0,99) ; le coût ETS échoue (0,38). Le modèle A,N,N **absorbe** un saut de niveau dans $\ell_t$ : pour lui, ce n'est pas une rupture.
  - Changements de **dynamique** ($\alpha,\sigma$ sans saut de moyenne) : le **coût ETS par morceaux obtient un F1 de 0,95**, contre 0,30 pour L2 et 0,35 pour rbf ($p<10^{-8}$). PELT « normal » sur les innovations ETS fait presque aussi bien (0,94), car un changement de σ apparaît comme un changement de variance des innovations.
- **PELT L2 sur les innovations ne détecte rien** dans les deux familles : les innovations ont une moyenne nulle par construction, et un saut de niveau n'y laisse qu'un pic isolé.
- **CUSUM en ligne** détecte les sauts de moyenne (rappel 0,91), mais produit 11 alarmes par rupture sur la famille « dynamics » : il détecte les changements de variance comme une suite de dérives.
- **COVID** : le coût ETS segmente la série en 4 ruptures (phases de dynamique homogène), contre 12 pour L2 qui découpe chaque montée de vague en paliers de moyenne (figure).
- **Apport méthodologique.** « ETS par morceaux » = PELT + coût de vraisemblance ETS : une détection de ruptures **sur le modèle** et non sur la moyenne, qui complète le §E3 du nb06 hors ligne.
''')

# ------------------------------------------------------------------ §4
md(r'''
## 4. Scénarios et gestion de stock

### 4a. Scénario de choc
- La GIRF du nb05 §1 sert d'outil de scénario : « que devient la prévision si le mois prochain dépasse la prévision de $2\sigma$ ? »
- Pour un modèle à erreur M, la réponse dépend du niveau.
- On l'illustre sur une série d'hospital avec son modèle retenu.

### 4b. Stock de sécurité sur un délai de réapprovisionnement (Snyder, Koehler & Ord 2002)
- **Besoin** : le stock $S$ qui couvre la demande cumulée $D_L=\sum_{h=1}^{L}y_{n+h}$ avec la probabilité $p$, c'est-à-dire le taux de service.
- **ETS simulé** : $S=\hat q_p(D_L)$ sur 4 000 trajectoires (graine 0). La corrélation entre horizons est incluse : le niveau est commun.
- **Approximation normale « indépendante »** : $S=\sum_h\hat y_{n+h}+z_p\,\sigma_1\sqrt L$, la pratique courante. Elle **ignore** que $\mathrm{Var}(D_L)=\sigma^2\sum_{h=1}^{L}\big(\sum_{j=0}^{L-h}\psi_j\big)^2>L\sigma^2$ dès que $\psi_j>0$.
- **Protocole** : 200 séries hospital et 200 séries M3 mensuelles, $L=3$, avec des taux cibles de 80 %, 90 %, 95 % et 99 %. On mesure le **taux de service atteint**, c'est-à-dire la part des séries où $D_L\le S$, et le stock moyen relatif.
''')
code(r'''
from ets.irf import girf
s = load_hospital()[1]; f = auto_ets(s.y_train, m=12).best
sig = np.sqrt(f.sigma2) * (abs(f.forecast(1)[0]) if f.spec.error == "M" else 1.0)
fig, ax = plt.subplots(figsize=(13, 4)); t1 = np.arange(len(s.y_train)); H = 24; t2 = np.arange(len(t1), len(t1) + H)
ax.plot(t1[-48:], s.y_train[-48:], color=P.INK, label="historique")
base = f.forecast(H); ax.plot(t2, base, color=P.INK2, label="prévision de base")
for k, c in ((2, P.ORANGE), (-2, P.BLUE)):
    sh = k * (f.sigma2 ** 0.5)   # choc en unités d'innovation (relative si erreur M)
    g = girf(f.spec, f.params, f.final_state, H, sh, f.sigma2 ** 0.5, n_paths=4000, seed=0, mode="add")
    ax.plot(t2, base + g["mean"], color=c, label=f"scénario : choc {k:+d}σ au mois 1")
    band(ax, t2, base + g["mean"] - 1.96 * g["se"], base + g["mean"] + 1.96 * g["se"], c, 0.25)
ax.set(title=f"hospital {s.id} — {f.spec.name} : propagation d'un choc (GIRF, 4 000 trajectoires)", xlabel="mois"); ax.legend(fontsize=8)
save(fig, "nb07_scenario"); plt.show()
''')
code(r'''
ST = pd.DataFrame(frame("stock"))
levels = (0.8, 0.9, 0.95, 0.99)
rows = []
for cat, g in list(ST.groupby("category")) + [("toutes", ST)]:
    for lv in levels:
        for k, lab_ in (("ets_sim", "ETS simulé"), ("normal_indep", "normale indépendante")):
            v, lo, hi = bootstrap_ci(100 * g[f"{k}:{lv}"], np.mean)
            rows.append({"données": cat, "cible (%)": 100 * lv, "méthode": lab_, "service atteint (%)": v, "IC95": f"[{lo:.1f}, {hi:.1f}]",
                         "stock / demande (méd.)": (g[f"{k}:{lv}:stock"] / g["demand"]).median()})
T4 = pd.DataFrame(rows); display(T4)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for a_, cat in zip(ax, ("hospital", "monthly")):
    g = T4[T4["données"] == cat]
    for lab_, c in (("ETS simulé", P.ORANGE), ("normale indépendante", P.BLUE)):
        gg = g[g["méthode"] == lab_]
        a_.plot(gg["cible (%)"], gg["service atteint (%)"], "o-", color=c, label=lab_)
    a_.plot([78, 100], [78, 100], color=P.INK, lw=0.8, ls="--", label="calibration parfaite")
    a_.set(title=f"Taux de service atteint — {cat} (L = 3)", xlabel="taux cible (%)", ylabel="taux atteint (%)"); a_.legend(fontsize=8)
save(fig, "nb07_stock"); plt.show()
for lv in levels:
    print(f"cible {lv}: Wilcoxon apparié (≈ test de signe sur 0/1) ETS vs normale : p = {paired_test(ST[f'ets_sim:{lv}'], ST[f'normal_indep:{lv}']):.2g}")
''')
md(r'''
### Conclusion du §4
- **Scénarios.** La GIRF transforme le modèle en outil de « et si ? ». Sur hospital HT2 (modèle M,N,N), un choc de ±2σ se propage comme un changement de niveau **permanent**. L'erreur étant multiplicative, le choc est relatif ; sa taille absolue dépend du niveau au moment du choc (cf. nb05 §1).
- **Stock de sécurité** (400 séries, $L=3$).
  - Les quantiles simulés par l'ETS donnent des taux de service **proches des cibles** : 80,8 / 88,8 / 94,0 / 97,3 % pour des cibles de 80 / 90 / 95 / 99 %.
  - L'approximation normale indépendante est systématiquement trop basse : 73,0 / 81,8 / 87,5 / 93,0 %.
  - Toutes les différences sont significatives ($p\le4\times10^{-5}$). Sur les M3 mensuelles, la normale indépendante manque la cible à 95 % de 11,5 points.
- **Raison.** La demande cumulée sur $L$ périodes a une variance $\sigma^2\sum_h(\sum_{j<h}\psi_j)^2 > L\sigma^2$, car un choc sur le niveau se répercute sur toutes les périodes suivantes. L'approximation courante $\sigma\sqrt L$ ignore cette corrélation, que la simulation inclut.
- **Coût.** Le stock ETS n'est que 2 à 4 % plus élevé, pour 7 à 10 points de service en plus.
- **Limite.** La légère sous-couverture à 99 % (97,3 %) rejoint celle des intervalles du papier : θ est fixé et le modèle conditionné.

## Synthèse du notebook 07
| Usage | Résultat principal | Concurrent le plus fort |
|---|---|---|
| Lissage | avant-arrière = meilleure moyenne mobile, sans réglage de $L$ ; non robuste | filtre médian (si valeurs aberrantes) |
| Imputation | **meilleur dans 6 configurations sur 6**, surtout sur les trous longs | STL + linéaire, AR |
| Anomalies | au niveau de STL + IQR ; filtre robuste décisif sur NYC (AP 0,37 → 0,64) | STL + IQR |
| Ruptures | coût « ETS par morceaux » : F1 0,95 sur les changements de dynamique | L2 pour les sauts de moyenne |
| Stocks | taux de service calibrés ; la normale indépendante sous-couvre de 7 à 10 points | — |

**Bilan.** Le formalisme espace d'état du papier sert bien au-delà de la prévision. Son filtre comble les trous mieux que les méthodes standard, ses innovations font un détecteur d'anomalies compétitif, sa vraisemblance donne un coût de rupture adapté aux changements de dynamique, et son simulateur donne des stocks calibrés. Ses deux faiblesses sont celles d'un filtre linéaire gaussien : il n'est pas robuste aux valeurs aberrantes (corrigé par Huber), et un saut de niveau est absorbé au lieu d'être signalé.
''')
build(C, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notebooks", "07_utilisations.ipynb"))
print("ok", len(C))
