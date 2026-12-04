import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbtools import SETUP, build

C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r'''
# 05 — Extensions de l'ETS et limites vues par la littérature (« limites 2 »)

**Papier :** Hyndman, Koehler, Snyder & Grose (2002), IJF 18, 439–454.

Le notebook 04 a mesuré les limites de l'algorithme en quatre familles. Ce notebook reprend chaque limite selon le schéma
**constat (nb04) → ce qu'en dit la littérature → l'extension publiée, testée ici → conclusion chiffrée**, puis sort de M3
(archive Monash).

| § | Limite (nb04) | Correction publiée | Notre test |
|---|---|---|---|
| 1 | chocs, intervalles, écart à ARIMA (famille 2 et 4) | intervalles analytiques (Hyndman et al. 2005), espace admissible (Hyndman, Akram & Archibald 2008) | **réponses impulsionnelles** (formules fermées, GIRF, bootstrap) |
| 2 | innovations autocorrélées, queues épaisses (famille 1) | BATS (De Livera et al. 2011), ADAM (Svetunkov 2023), LGT/SGT (Smyl et al.) | **ETS + AR**, **ETS bayésien de Student** |
| 3 | pas d'exogène ni de saisonnalité multiple (famille 2) | ETSX (Hyndman et al. 2008, ch. 9), TBATS, MSTL (Bandara et al. 2025) | **ETSX**, **MSTL + ETS** sur NYC taxi |
| 4 | positivité | Akram, Hyndman & Ord (2009) ; Box-Cox | **Box-Cox (Guerrero)**, **Yeo-Johnson** |
| 5 | sélection instable (famille 3) | AICc (Hyndman & Khandakar 2008), bagging (Bergmeir et al. 2016), FFORMS/FFORMA | **AICc**, **ETS bagué**, **sélection apprise** |
| 6 | intervalles (famille 4) | intervalles analytiques (2005) | **analytique contre simulé** |
| 7 | une seule base de données | Monash (Godahewa et al. 2021) | **4 jeux, 1 204 séries, comparaison aux MASE publiés** |

**Reproductibilité.** Toutes les graines sont fixées (indiquées dans chaque protocole). Les calculs longs sont dans
`code/ets/research.py` (lancement : `python scripts/run_research.py --part <partie> --size full`) ; ce notebook relit le cache
`results/extensions/`. Les figures sont enregistrées dans `rapport/figures/nb05_*.png`.
''')
code(SETUP)

# =============================================================================== §1 IRF
md(r'''
## 1. Réponses impulsionnelles : comment un choc se propage dans un modèle ETS

**Objectif.**
- Quantifier l'effet d'un choc d'innovation $\varepsilon_t$ sur les observations futures $y_{t+j}$.
- En déduire, théoriquement, pourquoi l'ETS échoue sur les dynamiques stationnaires (AR(2), EEG : nb04 §3.2).
- Relier les chocs à la largeur des intervalles (nb04 §6) et à la région de paramètres admissibles.

**Modèle.**
- **Forme linéaire.** Pour les modèles sans composante multiplicative (tendance N, A, D ; saison N, A), on écrit l'erreur brute $e_t=y_t-\mu_t$. Le modèle espace d'état du papier s'écrit alors exactement
$$y_t = w'x_{t-1} + e_t,\qquad x_t = F x_{t-1} + g\,e_t ,\qquad x_t=(\ell_t, b_t, s_t,\dots,s_{t-m+1})'.$$
- **Réponse impulsionnelle** (poids $\psi$ de la représentation MA($\infty$)) :
$$y_{t+j} = \mu_{t+j\mid t-1} + \sum_{i=0}^{j}\psi_i\, e_{t+j-i},\qquad \psi_0=1,\quad \psi_j = w'F^{\,j-1}g .$$
- **Variance de prévision** (erreur additive) : $v_h=\sigma^2\big(1+\sum_{j=1}^{h-1}\psi_j^2\big)$.
- **Matrice d'actualisation.** En substituant $e_t$, on obtient $x_t=(F-gw')x_{t-1}+g\,y_t$, avec $D=F-gw'$. La prévision s'écrit donc $\mu_{t+1}=\sum_{j\ge0}k_j y_{t-j}$, avec $k_j=w'D^{j}g$. Le modèle est **prévisible** si les valeurs propres de $D$ sont dans le disque unité : c'est la région admissible de Hyndman, Akram & Archibald (2008).
- **Modèles non linéaires** (composante M, ou erreur M) : la réponse dépend de l'état $x$ au moment du choc. On utilise la **réponse impulsionnelle généralisée** (Koop, Pesaran & Potter 1996), estimée par simulation avec tirages communs :
$$\mathrm{GIRF}(j;\delta,x)=\mathbb E\,[\,y_{t+j}\mid \varepsilon_t+\delta,\,x\,]-\mathbb E\,[\,y_{t+j}\mid x\,].$$

**Mise en œuvre.**
- $(F,g,w)$ s'obtient en appliquant les récursions du papier (`recursions.update_state`) aux vecteurs de la base canonique. C'est exact parce qu'elles sont affines.
- Toutes les conventions du papier sont donc respectées : pente mise à jour par $\alpha\beta e_t$, premier pas non amorti pour la tendance D.

**Hypothèses.**
- Paramètres connus. Le §1.4 ajoute l'incertitude d'estimation par bootstrap.
- Il n'y a qu'**une** source d'erreur : la réponse est celle à une *innovation* et non à un choc structurel identifié. Ce n'est **pas** un effet causal.

**Protocole.**
1. Courbes théoriques ;
2. contrôles de cohérence (équivalences ARIMA, GIRF linéaire = formule fermée) ;
3. dépendance à l'état des modèles multiplicatifs (5 000 trajectoires, graine 0) ;
4. bandes bootstrap sur 6 séries réelles ou simulées (100 réestimations, graine 0) ;
5. région de prévisibilité.
''')
code(r'''
from ets import parse_spec, ETSParams, ETSState
from ets.irf import psi_weights, arima_psi, girf, smoothing_weights, is_forecastable, discount_matrix
H = 40
j = np.arange(H)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip((0.1, 0.3, 0.8), P.PAL):
    ax[0].plot(j, psi_weights(parse_spec("A,N,N"), ETSParams(a), H), color=c, label=f"A,N,N  α={a}")
ax[0].plot(j, psi_weights(parse_spec("A,A,N"), ETSParams(0.3, 0.1), H), color=P.VIOLET, label="A,A,N  α=0.3, β=0.1")
ax[0].plot(j, psi_weights(parse_spec("A,D,N"), ETSParams(0.3, 0.1, phi=0.9), H), color=P.PINK, ls="--",
           label="A,D,N  φ=0.9")
psi_ar2 = arima_psi([1.6, -0.9], [], 0, H)
ax[0].plot(j, psi_ar2, color=P.INK, lw=2.5, label="AR(2) du nb04 (stationnaire)")
ax[0].axhline(0, color=P.INK2, lw=0.8)
ax[0].set(title="Réponse ψ_j à un choc unitaire", xlabel="horizon j", ylabel="ψ_j"); ax[0].legend(fontsize=8)
sp = parse_spec("A,N,A", 12)
ax[1].stem(j, psi_weights(sp, ETSParams(0.2, gamma=0.3), H), basefmt=" ")
ax[1].set(title="A,N,A (m=12, α=0.2, γ=0.3)", xlabel="horizon j", ylabel="ψ_j")
# variance de prévision relative
for (nm, p), c in zip((("A,N,N", ETSParams(0.3)), ("A,A,N", ETSParams(0.3, 0.1)), ("A,D,N", ETSParams(0.3, 0.1, phi=0.9))), P.PAL):
    ps = psi_weights(parse_spec(nm), p, H)
    ax[2].plot(j + 1, np.sqrt(np.cumsum(ps ** 2)), color=c, label=nm)
ax[2].plot(j + 1, np.sqrt(np.cumsum(psi_ar2 ** 2)), color=P.INK, lw=2.5, label="AR(2)")
ax[2].set(title="√v_h / σ", xlabel="horizon h", ylabel="√v_h / σ"); ax[2].legend(fontsize=8)
save(fig, "nb05_irf_theorie"); plt.show()
''')
code(r'''
# Contrôles de cohérence (exacts à la précision machine)
rows = []
for a in (0.1, 0.5, 0.9):
    rows.append({"contrôle": f"A,N,N α={a} vs ARIMA(0,1,1), θ=α-1",
                 "écart max": np.max(np.abs(psi_weights(parse_spec("A,N,N"), ETSParams(a), 30) - arima_psi([], [a - 1], 1, 30)))})
for a, b in ((0.3, 0.1), (0.6, 0.5)):
    bs = a * b
    rows.append({"contrôle": f"A,A,N α={a}, β={b} vs ARIMA(0,2,2)",
                 "écart max": np.max(np.abs(psi_weights(parse_spec("A,A,N"), ETSParams(a, b), 30)
                                         - arima_psi([], [a + bs - 2, 1 - a], 2, 30)))})
for nm, p, st in (("A,A,N", ETSParams(0.4, 0.2), ETSState(10.0, 1.0)),
                  ("A,D,A", ETSParams(0.3, 0.2, 0.1, 0.9), ETSState(10.0, 1.0, np.zeros(4)))):
    spx = parse_spec(nm, 4)
    g = girf(spx, p, st, 20, 1.5, 1.0, n_paths=100)
    rows.append({"contrôle": f"GIRF simulée = 1.5 ψ (modèle linéaire {nm})",
                 "écart max": np.max(np.abs(g["mean"] - 1.5 * psi_weights(spx, p, 20)))})
display(pd.DataFrame(rows))
''')
code(r'''
# Modèles non linéaires : la réponse dépend de l'état (GIRF, choc +2σ, 5000 trajectoires, graine 0)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
cases = [("M,N,N", ETSParams(0.3), 0.05), ("M,A,N", ETSParams(0.3, 0.2), 0.05), ("A,M,N", ETSParams(0.3, 0.2), 1.0)]
for a_, (nm, p, sig) in zip(ax, cases):
    spx = parse_spec(nm)
    for lvl, c in zip((50, 100, 200), P.PAL):
        st = ETSState(lvl, 1.0 if spx.trend in ("A", "D") else (1.02 if spx.trend == "M" else 0.0))
        g = girf(spx, p, st, 24, 2 * sig, sig, n_paths=5000, seed=0)
        a_.plot(np.arange(24), g["mean"], color=c, label=f"niveau ℓ = {lvl}")
        band(a_, np.arange(24), g["mean"] - 1.96 * g["se"], g["mean"] + 1.96 * g["se"], c, 0.25)
    a_.set(title=f"GIRF de ETS({nm}), choc +2σ", xlabel="horizon j", ylabel="Δ E[y_{t+j}]"); a_.legend(fontsize=8)
save(fig, "nb05_girf_etat"); plt.show()
print("Erreur M : le choc relatif est proportionnel au niveau -> réponse absolue ∝ ℓ ; tendance M : la réponse croît "
      "géométriquement avec l'horizon (pas de borne).")
''')
code(r'''
# Incertitude d'estimation : bandes bootstrap (100 réestimations du même modèle, graine 0)
IR = frame("irf_boot")
fig, axs = plt.subplots(2, 3, figsize=(15, 7.5)); axs = axs.ravel()
rows = []
for a_, r in zip(axs, IR):
    jj = np.arange(len(r["point"]))
    q = np.nanquantile(r["bands"], [0.05, 0.5, 0.95], axis=0)
    band(a_, jj, q[0], q[2], P.BLUE, 0.25, "bande bootstrap 90 %")
    a_.plot(jj, r["point"], color=P.ORANGE, lw=2, label="estimation ponctuelle")
    a_.plot(jj, q[1], color=P.BLUE, ls="--", lw=1, label="médiane bootstrap")
    a_.axhline(0, color=P.INK2, lw=0.8)
    a_.set(title=f"{r['source']} {r['sid']} — {r['model']}", xlabel="horizon j", ylabel="réponse (unités de y)")
    rows.append({"série": f"{r['source']} {r['sid']}", "modèle": r["model"], "réestimations OK": len(r["bands"]),
                 "échecs": r["fails"], "réponse j=12 (pt)": r["point"][min(12, len(jj) - 1)],
                 "IC90 bas": q[0][min(12, len(jj) - 1)], "IC90 haut": q[2][min(12, len(jj) - 1)]})
axs[0].legend(fontsize=8)
save(fig, "nb05_irf_bootstrap"); plt.show()
display(pd.DataFrame(rows))
''')
code(r'''
# Région de prévisibilité de A,A,N dans le plan (α, β) du papier (pente mise à jour par αβ)
aa = np.linspace(0.01, 2.2, 220); bb = np.linspace(0.01, 1.6, 160)
Z = np.array([[np.max(np.abs(np.linalg.eigvals(discount_matrix(parse_spec("A,A,N"), ETSParams(a, b))))) for a in aa] for b in bb])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
cs = ax[0].contourf(aa, bb, Z, levels=[0, 0.5, 0.8, 0.95, 1.0, 1.5, 3], cmap="Blues_r")
ax[0].contour(aa, bb, Z, levels=[1.0], colors=P.ORANGE, linewidths=2)
ax[0].add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.8, fill=False, ec=P.INK, lw=2, ls="--"))
ax[0].text(0.12, 0.92, "bornes du papier [0.1, 0.9]²", fontsize=8)
ax[0].set(title="max |valeur propre de D| (A,A,N) ; orange : frontière = 1", xlabel="α", ylabel="β (pente : αβ)")
plt.colorbar(cs, ax=ax[0])
for a, c in zip((0.1, 0.5, 1.5), P.PAL):
    ax[1].plot(np.arange(30), smoothing_weights(parse_spec("A,N,N"), ETSParams(a), 30), "o-", ms=3, color=c, label=f"α = {a}")
ax[1].set(title="Poids k_j de y_{t-j} dans la prévision (A,N,N)", xlabel="retard j", ylabel="k_j"); ax[1].legend()
save(fig, "nb05_region_prevision"); plt.show()
frac = np.mean(Z[(bb[:, None] >= 0.1) & (bb[:, None] <= 0.9) & (aa[None] >= 0.1) & (aa[None] <= 0.9)] < 1)
print(f"Part du carré [0.1, 0.9]² qui est prévisible : {100 * frac:.1f} %  ->  les bornes du papier sont un SOUS-ensemble "
      "strict de la région admissible (qui va jusqu'à α ≈ 2) : c'est ce que relâcher les bornes exploite (nb04 §5.5).")
''')
md(r'''
### Conclusion du §1
- **Contrôles exacts.** Les ψ de A,N,N et A,A,N coïncident avec ceux d'ARIMA(0,1,1) et d'ARIMA(0,2,2) à $10^{-14}$ près. La GIRF simulée d'un modèle linéaire retrouve $\delta\,\psi_j$ à $10^{-15}$ près, ce qui valide la construction de $(F,g,w)$ et le simulateur.
- **Pourquoi l'ETS échoue sur l'AR(2) et l'EEG (nb04 §3.2).** Pour tout ETS, $\psi_j$ ne tend jamais vers 0 : $\psi_j=\alpha$ pour A,N,N, $\psi_j$ croît linéairement pour A,A,N, et $\psi_j\to\alpha(1+\beta\phi/(1-\phi))$ pour A,D,N. **Tout choc est donc permanent** (racine unitaire). Les ψ d'un AR(2) stationnaire oscillent puis s'éteignent. Aucun paramètre ETS ne produit cette forme, et l'écart-type de prévision croît sans borne au lieu de saturer. C'est une limite structurelle de la classe, pas un défaut d'estimation.
- **Saison.** A,N,A ajoute des pics de hauteur $\gamma$ aux retards $m, 2m, \dots$ : un choc déforme durablement le profil saisonnier.
- **Modèles non linéaires.** Avec une erreur M, la réponse absolue est proportionnelle au niveau (elle double quand $\ell$ passe de 100 à 200). Avec une tendance M, elle croît géométriquement avec l'horizon. Le « choc type » n'existe donc pas hors de la classe linéaire.
- **Incertitude d'estimation** (100 réestimations bootstrap, aucun échec). Les bandes à 90 % de la réponse à $j=12$ sont larges : de ×0,25 à ×1,7 autour de l'estimation ponctuelle pour hospital H1 et M3 N700. La réponse à un choc est donc **mal identifiée sur des séries courtes**, ce qui rejoint l'instabilité de la sélection (§5).
- **Prévisibilité.** Le carré $[0{,}1;0{,}9]^2$ du papier est inclus à 100 % dans la région admissible ($\rho(D)<1$), qui s'étend jusqu'à $\alpha\approx2$. Les bornes du papier sont donc **plus restrictives que nécessaire**, comme l'ont formalisé Hyndman, Akram & Archibald (2008).
- **Limite de l'analyse.** Ce sont des réponses à une innovation, sans identification structurelle : elles ne disent rien de causal.
''')

# =============================================================================== §2 famille 1
md(r'''
## 2. Famille 1 — innovations autocorrélées et non gaussiennes

**Constat (nb04, tableau `tab:hyp`).**
- Des innovations AR(1) avec $\rho=0{,}6$ divisent par deux le taux de modèle correct, et l'ETS ne bat plus la marche aléatoire.
- Les queues épaisses doublent le MSIS de A,N,N.
- La sous-couverture des intervalles se concentre sur les séries courtes.

**Littérature.**
- **BATS/TBATS** (De Livera, Hyndman & Snyder 2011) ajoutent des erreurs ARMA à l'ETS.
- **ADAM** (Svetunkov 2023) autorise des innovations non gaussiennes (Laplace, Student, log-normale…).
- **LGT/SGT** (Smyl et al., `Rlgt`) et l'article *Fast Gibbs LSGT* (2025) utilisent une loi de Student et une échelle qui dépend du niveau, en bayésien.
- **Gelper, Fried & Croux (2010)** proposent un lissage robuste aux valeurs aberrantes (repris au nb07).

### 2a. ETS + AR(p) sur les innovations
**Modèle.**
- Étape 1 : on ajuste l'ETS et on calcule $\hat\varepsilon_t$.
- Étape 2 : on ajuste un AR(p) sans constante sur ces innovations, $\hat\varepsilon_t=\sum_{i=1}^p\phi_i\hat\varepsilon_{t-i}+a_t$. L'ordre $p\in\{0,\dots,5\}$ est choisi par AIC sur un échantillon commun, et $p=0$ redonne l'ETS.
- Prévision : on simule $\varepsilon_{n+1..n+h}$ par l'AR, en partant des dernières innovations observées, et on les **injecte dans la récursion ETS**. Ponctuel = moyenne de 2 000 trajectoires ; intervalle = quantiles 2,5–97,5 %.
- C'est une approximation en deux étapes de BATS (l'estimation conjointe y est complète).

**Protocole.**
- Mêmes scénarios et **mêmes graines** que le nb04 : $\rho\in\{0, 0{,}3, 0{,}6\}$ × 3 modèles de base × 100 séries, $n=100$, $h=8$.
- Puis 200 séries M3 (50 par catégorie), avec le modèle retenu au nb02.
- Test de Wilcoxon apparié.
''')
code(r'''
A = pd.DataFrame(frame("ets_ar_synth"))
A["gain MASE (%)"] = 100 * (A["ets:mase"] - A["ets_ar:mase"]) / A["ets:mase"]
rows = []
for (sc, base), g in A.groupby(["scenario", "base"]):
    v, lo, hi = bootstrap_ci(g["ets_ar:mase"] - g["ets:mase"], np.median)
    rows.append({"scénario": sc, "modèle vrai": base, "n": len(g), "p>0 (%)": 100 * (g["p"] > 0).mean(),
                 "MASE ETS (méd.)": g["ets:mase"].median(), "MASE ETS+AR (méd.)": g["ets_ar:mase"].median(),
                 "Δ médian [IC95]": f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                 "Wilcoxon p": Rs.paired_test(g["ets:mase"], g["ets_ar:mase"]) if hasattr(Rs, "paired_test") else np.nan,
                 "couv. ETS": g["ets:coverage"].mean(), "couv. ETS+AR": g["ets_ar:coverage"].mean()})
from ets.limits import paired_test
for r in rows:
    g = A[(A.scenario == r["scénario"]) & (A.base == r["modèle vrai"])]
    r["Wilcoxon p"] = paired_test(g["ets:mase"], g["ets_ar:mase"])
T2a = pd.DataFrame(rows); display(T2a)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
order = ["gauss", "ar1_0.3", "ar1_0.6"]
data = [A[A.scenario == s]["gain MASE (%)"].clip(-60, 60) for s in order]
ax[0].boxplot(data, labels=["ρ = 0 (témoin)", "ρ = 0.3", "ρ = 0.6"], showfliers=False)
ax[0].axhline(0, color=P.ORANGE)
ax[0].set(title="Gain relatif de MASE de ETS+AR (> 0 : mieux)", ylabel="%")
cov = A.groupby("scenario")[["ets:coverage", "ets_ar:coverage"]].mean().loc[order]
x = np.arange(3)
ax[1].bar(x - 0.2, cov["ets:coverage"], 0.4, label="ETS", color=P.BLUE)
ax[1].bar(x + 0.2, cov["ets_ar:coverage"], 0.4, label="ETS + AR", color=P.ORANGE)
ax[1].axhline(95, color=P.INK, ls="--", lw=1); ax[1].set_xticks(x, ["ρ = 0", "ρ = 0.3", "ρ = 0.6"])
ax[1].set(title="Couverture des intervalles à 95 %", ylabel="%", ylim=(50, 100)); ax[1].legend()
save(fig, "nb05_ets_ar_synth"); plt.show()
''')
code(r'''
M = pd.DataFrame(frame("ets_ar_m3"))
M["résidus autocorrélés (Ljung-Box p<0.05)"] = M["lb_p"] < 0.05
g = M.groupby("résidus autocorrélés (Ljung-Box p<0.05)")
T2b = pd.DataFrame({"séries": g.size(), "p>0 (%)": g.apply(lambda d: 100 * (d.p > 0).mean()),
                    "MASE ETS (méd.)": g["ets:mase"].median(), "MASE ETS+AR (méd.)": g["ets_ar:mase"].median(),
                    "Wilcoxon p": g.apply(lambda d: paired_test(d["ets:mase"], d["ets_ar:mase"])),
                    "couv. ETS": g["ets:coverage"].mean(), "couv. ETS+AR": g["ets_ar:coverage"].mean()})
display(T2b)
''')
md(r'''
### 2b. ETS bayésien à innovations de Student et échelle dépendant du niveau (inspiré de LGT/LSGT)

**Modèle.** On garde la forme à erreur brute du papier, avec des récursions inchangées :
$$e_t = s_t\,u_t,\quad u_t\sim t_\nu,\qquad s_t=\sigma\,(|\mu_t|/\bar y)^{\tau},\qquad x_t=f(x_{t-1})+g(x_{t-1})\,e_t .$$
- $\tau=0$ redonne l'erreur additive, $\tau=1$ l'erreur relative (multiplicative). **Le type d'erreur devient un paramètre continu estimé** au lieu d'un choix discret par AIC.
- $\nu$ mesure l'épaisseur des queues : $\nu\to\infty$ correspond au cas gaussien.

**A priori.**
- $\alpha,\beta,\gamma\sim\mathcal U(0,1)$ ; $\phi\sim\mathcal U(0{,}8;0{,}98)$ ; $\tau\sim\mathcal U(0,1)$.
- $\sigma\sim$ demi-Cauchy$(0,s_y)$ ; $\nu-2\sim\Gamma(2;0{,}1)$ (Juárez & Steel 2010).
- $x_0$ est fixé au maximum de vraisemblance gaussien. C'est un choix assumé, de type « bayésien empirique » sur l'état initial.

**Échantillonneur.**
- Metropolis à marche aléatoire dans l'espace transformé (logit/log), avec une covariance adaptée pendant le chauffage (Haario et al. 2001).
- 4 chaînes × 4 000 itérations, dont 2 000 de chauffage, avec un amincissement de 5.
- Diagnostics $\hat R$ (« split ») et taille d'échantillon effective (ESS).
- La loi prédictive intègre l'incertitude sur **tous** les paramètres.

**Protocole.**
- Les 80 séries annuelles et trimestrielles M3 du bootstrap du nb04 (graine 0).
- On compare la couverture et le MSIS à l'ETS gaussien à $\hat\theta$ fixé (papier) et au bootstrap avec réestimation (nb04 §6.3).
''')
code(r'''
from ets.limits import load_part
B = pd.DataFrame(frame("bayes")).set_index("id")
boot = pd.DataFrame(list(load_part("bootstrap").values())).set_index("id")
J = B.join(boot[["fixe:coverage", "fixe:msis", "réestimé:coverage", "réestimé:msis"]], how="inner")
rows = []
for cat, g in J.groupby("category"):
    for lab, c, s in (("gaussien, θ fixé (papier)", "fixe:coverage", "fixe:msis"),
                      ("bootstrap + réestimation (nb04)", "réestimé:coverage", "réestimé:msis"),
                      ("bayésien Student (ce nb)", "bayes:coverage", "bayes:msis")):
        v, lo, hi = bootstrap_ci(g[c], np.mean)
        rows.append({"catégorie": cat, "méthode": lab, "séries": len(g), "couverture moy. (%)": v,
                     "IC95": f"[{lo:.1f}, {hi:.1f}]", "MSIS médian": g[s].median()})
T2c = pd.DataFrame(rows); display(T2c)
print(f"Diagnostics : R-hat max médian = {B['rhat_max'].median():.3f} ; part des séries avec R-hat max < 1.1 : "
      f"{100 * (B['rhat_max'] < 1.1).mean():.0f} % ; ESS min médian = {B['ess_min'].median():.0f} ; "
      f"acceptation moyenne = {B['acceptance'].mean():.2f}")
print("Wilcoxon couverture bayes vs fixe :", paired_test(J["bayes:coverage"], J["fixe:coverage"]),
      "; MSIS bayes vs fixe :", paired_test(J["bayes:msis"], J["fixe:msis"]),
      "; MSIS bayes vs bootstrap :", paired_test(J["bayes:msis"], J["réestimé:msis"]))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(B["post:tau"], bins=15, color=P.BLUE); ax[0].set(title="Moyenne a posteriori de τ", xlabel="τ (0 = additif, 1 = relatif)", ylabel="séries")
ax[1].hist(np.clip(B["post:nu"], 0, 60), bins=15, color=P.ORANGE); ax[1].set(title="Moyenne a posteriori de ν", xlabel="ν (queues épaisses si petit)")
for cat, c in (("yearly", P.BLUE), ("quarterly", P.ORANGE)):
    g = J[J.category == cat]
    ax[2].scatter(g["fixe:msis"], g["bayes:msis"], s=14, color=c, label=cat)
lim = [0, np.nanquantile(J[["fixe:msis", "bayes:msis"]].values, 0.95)]
ax[2].plot(lim, lim, color=P.INK, lw=1); ax[2].set(xlim=lim, ylim=lim, title="MSIS par série", xlabel="gaussien θ fixé", ylabel="bayésien Student"); ax[2].legend()
save(fig, "nb05_bayes_resume"); plt.show()
''')
code(r'''
# Illustration complète sur une série (MCMC relancé ici, ~10 s) : traces, lois a posteriori, prévision
from ets.bayes import BayesETS
from ets.m3data import load_m3
s = [x for x in load_m3(["yearly"]) if x.id == J[J.category == "yearly"].index[0]][0]
from ets.limits import load_m3_results
best = {r["id"]: r["best"] for r in load_m3_results(["yearly"])}[s.id]
bm = BayesETS(s.y_train, parse_spec(best, s.m)).sample(seed=0)
Pd = bm.param_draws()
fig, ax = plt.subplots(2, len(bm.names), figsize=(4 * len(bm.names), 6))
for k, n in enumerate(bm.names):
    for c in range(Pd.shape[0]):
        ax[0, k].plot(Pd[c, :, k], lw=0.6)
        ax[1, k].hist(Pd[c, :, k], bins=25, alpha=0.4)
    ax[0, k].set(title=f"trace de {n}"); ax[1, k].set(title=f"a posteriori de {n}")
save(fig, f"nb05_bayes_traces"); plt.show()
display(pd.DataFrame(bm.diagnostics()).T)
paths = bm.predictive_paths(s.h)
fig, ax = plt.subplots(figsize=(10, 4))
t1 = np.arange(s.n); t2 = np.arange(s.n, s.n + s.h)
ax.plot(t1, s.y_train, color=P.INK, label="apprentissage"); ax.plot(t2, s.y_test, "o", color=P.INK, label="test")
q = np.quantile(paths, [0.025, 0.5, 0.975], axis=0)
band(ax, t2, q[0], q[2], P.ORANGE, 0.25, "prédictive bayésienne 95 %"); ax.plot(t2, q[1], color=P.ORANGE)
from ets.estimation import fit_ets
f0 = fit_ets(s.y_train, parse_spec(best, s.m))
lo0, hi0 = f0.prediction_intervals(s.h, rng=0)
ax.plot(t2, lo0, "--", color=P.BLUE, label="gaussien θ fixé 95 %"); ax.plot(t2, hi0, "--", color=P.BLUE)
ax.set(title=f"M3 {s.id} ({best}) : intervalle bayésien contre intervalle du papier", xlabel="t", ylabel="y"); ax.legend(fontsize=8)
save(fig, "nb05_bayes_prevision"); plt.show()
''')
md(r'''
### Conclusion du §2
- **ETS + AR, simulations** (900 séries).
  - Le gain de MASE est petit et **non significatif** dans 7 cas sur 9 : Δ médian de −0,007 à +0,006, $p\ge0{,}05$. La seule amélioration nette est A,A,N avec $\rho=0{,}3$ (−0,007, $p=0{,}002$).
  - La couverture gagne environ 1 point partout (par exemple 90,0 → 91,9 % pour $\rho=0{,}6$).
  - Le mauvais choix de modèle provoqué par l'autocorrélation (nb04) n'est donc pas réparé par une correction a posteriori des résidus : l'AR corrige l'erreur de l'horizon 1, mais la sélection a déjà eu lieu.
- **ETS + AR, M3** (200 séries). Sur les 36 séries dont les résidus sont autocorrélés (Ljung-Box), l'AR est choisi dans 89 % des cas, mais le MASE ne baisse pas (1,034 → 1,063, $p=0{,}76$). La couverture gagne 2 points.
- **ETS bayésien de Student** (80 séries M3, $\hat R<1{,}1$ pour 99 % des séries, ESS minimal médian de 320).
  - Annuelles : la couverture passe de 70,8 % (papier) à **86,7 %**, contre 77,5 % pour le bootstrap avec réestimation. Le MSIS médian est le meilleur des trois (11,1 contre 13,0 et 17,2).
  - Trimestrielles : 82,8 → 91,6 %, au niveau du bootstrap (92,2 %).
  - Le gain de couverture face au papier est très significatif ($p=3\times10^{-5}$), et le MSIS est meilleur que celui du bootstrap ($p=0{,}048$).
  - **Intégrer l'incertitude sur les paramètres et des queues plus épaisses comble l'essentiel de la sous-couverture du papier.** Sur les annuelles, il reste environ 8 points d'écart, attribuables à l'incertitude sur le modèle, que le MCMC ne traite pas.
- **Ce que disent les paramètres.** La moyenne a posteriori de τ est étalée entre 0 et 1, et ν est souvent grand mais avec de larges intervalles. Sur des séries de 20 à 40 points, les données ne tranchent pas entre erreur additive et erreur multiplicative, ce qui explique pourquoi le choix discret par AIC entre A et M est instable.
- **Limites.** $x_0$ est fixé au MV, et le Metropolis adaptatif est lent pour une utilisation à grande échelle : environ 7 s par série, contre quelques ms pour le Gibbs de LSGT.
''')

# =============================================================================== §3 NYC
md(r'''
## 3. Famille 2 — variables exogènes et saisonnalités multiples (NYC taxi, TP2)

**Constat (nb04 §3.4).** L'ETS (m = 7, au jour) obtient un MASE de 2,61. Il fait moins bien que le naïf saisonnier (2,04) et que l'ARIMAX (1,79), qui reçoit une indicatrice « jour atypique » (fêtes, marathon, blizzard annoncé).

**Littérature.**
- **ETSX** : ETS avec régresseurs (Hyndman et al. 2008, ch. 9 ; ADAM).
- Saisonnalités multiples : Holt-Winters double ou triple (Taylor 2003, 2010), **TBATS** (De Livera et al. 2011), **MSTL** (Bandara, Hyndman & Bergmeir, IJOR 2025 ; arXiv 2021).

**Modèles testés.**
- **ETSX par backfitting** : $y_t = x_t'\beta + z_t$, avec $z_t\sim$ ETS.
  - Initialisation : $\beta_0$ par MCO de $y$ sur $X$.
  - On itère 5 fois : $z=y-X\beta$ → ETS($z$) → $\beta \leftarrow \beta+\mathrm{MCO}\big(y-\hat\mu^{(z)}-X\beta \text{ sur } X\big)$.
  - Prévision : $\hat z_{n+h}+x_{n+h}'\beta$. La variable exogène est connue à l'avance : le blizzard avait été annoncé.
- **MSTL + ETS** : $y_t=T_t+S^{(48)}_t+S^{(336)}_t+R_t$ au pas de 30 minutes.
  - La série désaisonnalisée $T+R$ est prévue par l'ETS non saisonnier, et chaque saison est prolongée par son dernier cycle (méthode « STLF »).
  - La prévision au pas de 30 minutes est sommée par jour, pour un MASE comparable.
  - Rappel : l'ETS ne peut pas traiter $m=336$ directement, faute de pouvoir estimer 336 états saisonniers.

**Protocole.**
- Même découpage qu'au nb04 : 28 derniers jours en test, MASE à l'échelle naïve saisonnière $m=7$.
- On isole les jours d'événements du test.
''')
code(r'''
N = get("nyc_ext")["nyc"]
lab = {"ets": "ETS (nb04)", "snaive": "naïf saisonnier", "arimax": "ARIMAX (nb04)", "etsx": "ETSX (backfitting)",
       "mstl7_ets": "MSTL(7) + ETS (jour)", "mstl_48_336_ets": "MSTL(48, 336) + ETS (30 min, agrégé)"}
ev = N["event_days_test"]
yt = N["y"][N["n"]:]
rows = []
for k, v in N["metrics"].items():
    e = np.abs(yt - N["forecasts"][k]["mean"])
    rows.append({"méthode": lab.get(k, k), "MASE": v["mase"], "couverture 95 %": v.get("coverage", np.nan),
                 "erreur abs. moy. jours atypiques": e[ev].mean(), "jours normaux": e[~ev].mean()})
T3 = pd.DataFrame(rows).sort_values("MASE"); display(T3)
fig, ax = plt.subplots(figsize=(14, 4.5))
d = N["dates"]; n = N["n"]
ax.plot(d[n - 56:], N["y"][n - 56:], color=P.INK, lw=2, label="observé")
for k, c in (("ets", P.BLUE), ("arimax", P.VIOLET), ("etsx", P.ORANGE), ("mstl_48_336_ets", P.AQUA)):
    ax.plot(d[n:], N["forecasts"][k]["mean"], color=c, label=lab[k])
for day in N["events"]:
    if pd.Timestamp(day) >= d[n - 56]:
        ax.axvline(pd.Timestamp(day), color=P.PINK, ls=":", lw=1)
ax.set(title="NYC taxi (jour) : 28 jours de test ; pointillés roses = jours atypiques (blizzard 26-27/01)", ylabel="passagers / jour")
ax.legend(fontsize=8, ncol=3); save(fig, "nb05_nyc_prevision"); plt.show()
''')
code(r'''
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
comp = N["mstl30_components"]
tt = np.arange(len(comp)) / 48
ax[0].plot(tt, comp[:, 0], color=P.BLUE, label="saison journalière (48)")
ax[0].plot(tt, comp[:, 1], color=P.ORANGE, label="saison hebdomadaire (336)")
ax[0].set(title="MSTL au pas de 30 min : les deux saisons (14 derniers jours d'apprentissage)", xlabel="jours", ylabel="passagers / 30 min"); ax[0].legend()
y30, cut = N["y30"], N["cut30"]; f30 = N["f30"]
k = 7 * 48
ax[1].plot(np.arange(k) / 48, y30[cut:cut + k], color=P.INK, label="observé")
ax[1].plot(np.arange(k) / 48, f30["mean"][:k], color=P.AQUA, label="MSTL + ETS")
band(ax[1], np.arange(k) / 48, f30["lo"][:k], f30["hi"][:k], P.AQUA, 0.2, "IC 95 %")
ax[1].set(title="Première semaine de test (30 min)", xlabel="jours", ylabel="passagers / 30 min"); ax[1].legend(fontsize=8)
save(fig, "nb05_nyc_mstl"); plt.show()
bp = np.array(N["forecasts"]["etsx"]["info"]["beta_path"]).ravel()
print("Backfitting ETSX : β (effet d'un jour atypique) par itération :", np.round(bp, 0))
''')
md(r'''
### Conclusion du §3
- **Classement NYC (MASE).** ARIMAX 1,79 < **ETSX 1,90** ≈ **MSTL(48, 336) + ETS 1,91** < naïf saisonnier 2,04 ≈ MSTL(7) + ETS 2,05 < ETS 2,61.
  - Les deux extensions publiées réduisent **de 85 % l'écart entre l'ETS et l'ARIMAX** : 0,82 → 0,12 point de MASE.
- **ETSX** gagne surtout sur les **jours atypiques** : erreur moyenne de 208 k contre 294 k pour l'ETS. L'effet estimé d'un jour atypique converge en 4 itérations de backfitting, vers β ≈ −123 000 passagers.
- **MSTL** gagne surtout sur les **jours normaux** : 70 k contre 113 k, la meilleure valeur de toutes les méthodes. En revanche, n'ayant pas la variable exogène, elle échoue sur le blizzard.
  - Les deux améliorations sont donc complémentaires : un ETSX sur données MSTL serait l'étape suivante.
- **Limites.**
  - Un seul découpage de test, sur 28 jours : les écarts de 0,01 entre ETSX et MSTL ne sont pas significatifs.
  - La couverture de MSTL au jour n'est pas calculée : additionner des quantiles à 30 minutes ne donne pas un quantile journalier.
''')

# =============================================================================== §4 positivité
md(r'''
## 4. Positivité — Box-Cox et Yeo-Johnson

**Constat (nb04 §4).** L'exclusion des modèles M coûte cher quand le vrai modèle est multiplicatif. La translation $y+c$ n'est pas neutre ($c$ devient un hyperparamètre), et le logarithme améliore la couverture.

**Littérature.**
- Akram, Hyndman & Ord (2009) : quels modèles multiplicatifs sont bien définis pour des données positives ?
- BATS : ETS sur la série transformée par **Box-Cox**.
- Modèles pour comptages : Snyder, Ord & Beaumont (2012), iETS (Svetunkov & Boylan). Ils sont cités mais non testés.

**Modèles.**
- **Box-Cox** : $y^{(\lambda)}=(y^\lambda-1)/\lambda$ ($\log y$ si $\lambda=0$), avec $\lambda$ choisi par la méthode de **Guerrero (1993)**, qui minimise le coefficient de variation de $s_i/\bar y_i^{\,1-\lambda}$ sur des sous-séries de longueur $m$. Il faut $y>0$.
- **Yeo-Johnson (2000)** prolonge Box-Cox à $\mathbb R$, ce qui permet les zéros et les valeurs négatives ; $\lambda$ est choisi par maximum de vraisemblance gaussien.
- L'ETS automatique est appliqué à la série transformée. Les trajectoires sont retransformées : les quantiles commutent avec une transformation croissante, et la moyenne des trajectoires corrige le biais de retransformation.

**Protocole.**
- Mêmes séries qu'au nb04 §4 (60 par jeu : A,M,N simulé, COVID, EEG, hospital).
- Comparaison à l'exclusion stricte, à la translation $c=1$ et au log du nb04.
''')
code(r'''
Tt = pd.DataFrame(frame("transform")).set_index("id")
pos = pd.DataFrame(list(load_part("positivity").values())).set_index("id")
J4 = Tt.join(pos[[c for c in pos.columns if c.split(":")[0] in ("exclude", "translate_1", "log") and c.split(":")[-1] in ("mase", "coverage", "msis")]], how="inner")
rows = []
for cat, g in J4.groupby("category"):
    for st, lab_ in (("exclude", "exclusion (nb04)"), ("translate_1", "translation c=1 (nb04)"), ("log", "log (nb04)"),
                     ("boxcox", "Box-Cox, λ de Guerrero"), ("yeojohnson", "Yeo-Johnson, λ MV")):
        if f"{st}:mase" not in g:
            continue
        ok = g[f"{st}:mase"].notna()
        rows.append({"jeu": cat, "stratégie": lab_, "séries traitées": int(ok.sum()), "MASE médian": g[f"{st}:mase"].median(),
                     "couverture moy.": g[f"{st}:coverage"].mean(), "MSIS médian": g[f"{st}:msis"].median()})
T4 = pd.DataFrame(rows); display(T4.pivot(index="stratégie", columns="jeu", values="MASE médian").round(3))
display(T4.pivot(index="stratégie", columns="jeu", values="couverture moy.").round(1))
display(T4.pivot(index="stratégie", columns="jeu", values="séries traitées"))
# comparaison équitable : uniquement les séries où la transformation a produit une prévision finie
for st in ("boxcox", "yeojohnson"):
    ok = J4[f"{st}:mase"].notna() & np.isfinite(J4[f"{st}:mase"])
    print(f"--- sous-ensemble où {st} est défini ({int(ok.sum())} séries) : MASE médian")
    display(J4[ok].groupby("category")[[f"{st}:mase", "log:mase", "translate_1:mase", "exclude:mase"]].median().round(3))
nan_yj = J4["yeojohnson:mase"].isna() | (J4["yeojohnson:mase"] > 1e3)
print(f"Yeo-Johnson : {int(nan_yj.sum())} séries sur {len(J4)} sans prévision utilisable (λ < 0 : l'inverse "
      "n'est défini que pour z < -1/λ, et la tendance extrapolée sort du domaine)")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for cat, c in zip(sorted(J4["category"].unique()), P.PAL):
    g = J4[J4.category == cat]
    if "boxcox:lambda" in g:
        ax[0].hist(g["boxcox:lambda"].dropna(), bins=15, alpha=0.5, color=c, label=cat)
    ax[1].hist(g["yeojohnson:lambda"].dropna(), bins=15, alpha=0.5, color=c, label=cat)
ax[0].set(title="λ de Box-Cox (Guerrero), séries > 0", xlabel="λ"); ax[1].set(title="λ de Yeo-Johnson (MV)", xlabel="λ")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); save(fig, "nb05_transformations"); plt.show()
''')
md(r'''
### Conclusion du §4
- **Box-Cox** (λ de Guerrero) n'est applicable qu'à 72 séries sur 195 : il faut $y>0$, ce qui exclut COVID, EEG et 80 % des A,M,N simulées.
  - Sur hospital, il est **neutre** (MASE 0,696 contre 0,689 à 0,704 pour les autres stratégies).
  - Sur les A,M,N, il échoue nettement (MASE médian de 7,7 contre 0,04 pour l'exclusion, qui garde la tendance M). Le λ de Guerrero (≈ 0,3) stabilise la **variance** sans linéariser la **tendance exponentielle** ; l'ETS additif sur cette échelle sous-extrapole donc la croissance.
- **Yeo-Johnson** (λ par MV) : pas de prévision utilisable pour 47 séries sur 195. Avec $\lambda<0$, l'inverse n'est défini que sur une demi-droite, et la tendance extrapolée en sort. Là où il est défini, il est rarement meilleur que la translation ou le log.
- **Conclusion.** Une transformation de puissance choisie par un critère de variance n'est pas un substitut aux composantes multiplicatives de l'ETS. Pour des données positives à croissance exponentielle, garder la tendance M (ou le log) est préférable, ce qui confirme la conclusion du nb04 pour la stratégie « log ».
- **Limites.** Il faudrait choisir λ par validation (prévision) plutôt que par stabilisation de variance. Les modèles pour comptages (Snyder, Ord & Beaumont 2012) ne sont pas testés.
''')

# =============================================================================== §5 famille 3
md(r'''
## 5. Famille 3 — critère, bagging et sélection apprise

**Constat (nb04 §5).**
- La sélection par AIC est presque un « pile ou face » : pour 67 à 84 % des séries, un concurrent est à moins de 2 points d'AIC.
- L'écart à l'oracle est grand, surtout pour $n\le 20$.
- La combinaison par poids d'Akaike ne récupère que 3 % de cet écart.

**Littérature.**
- **Révision des auteurs** (Hyndman & Khandakar 2008 ; Hyndman et al. 2008) : estimation par MLE au lieu de l'AMSE, sélection par **AICc**, $\beta\le\alpha$, tendance M exclue par défaut, espace admissible au lieu de bornes ad hoc (cf. §1, valeurs propres de $D$).
- **Bagging** (Bergmeir, Hyndman & Benítez 2016) ; son efficacité vient de la réduction de l'incertitude sur le *modèle* (Petropoulos, Hyndman & Bergmeir 2018).
- **Sélection apprise** à partir de caractéristiques : FFORMS (Talagala, Hyndman & Athanasopoulos 2023, J. Forecast.) et FFORMA (Montero-Manso et al. 2020, 2e de M4), dans l'esprit du cours AST2.
- **Cités, non testés** : MAPA (Kourentzes et al. 2014), lissage exponentiel complexe CES (Svetunkov et al. 2022), effet de rétrécissement des critères multi-horizons comme l'AMSE (Svetunkov, Kourentzes & Killick 2024, Comput. Stat.).

### 5a. AICc et décompte des états (sans réajustement)
- $\mathrm{AICc}=\mathrm{AIC}+\dfrac{2k(k+1)}{n-k-1}$, pénalité infinie si $n\le k+1$.
- On compare $k$ = paramètres seuls (convention du papier) et $k$ = paramètres + états initiaux (convention moderne).
- **Données** : les 3 003 séries M3, à partir des vraisemblances du nb02 ; il n'y a aucun calcul nouveau.
''')
code(r'''
from ets.extensions import aicc_analysis
R3 = load_m3_results()
AC = aicc_analysis(R3)
crit = ["AIC (papier)", "AIC (+ états)", "AICc", "AICc (+ états)", "BIC", "oracle"]
rows = {}
for cat, g in AC.groupby("category"):
    rows[cat] = {c: g[c].mean() for c in crit}
rows["toutes"] = {c: AC[c].mean() for c in crit}
T5a = pd.DataFrame(rows).T[crit]; display(T5a.round(2))
print("Wilcoxon (toutes séries) vs AIC du papier :", {c: f"{paired_test(AC['AIC (papier)'], AC[c]):.2g}" for c in crit[1:-1]})
small = AC[AC.n <= 20]
print(f"Séries courtes (n ≤ 20, {len(small)} séries) : AIC {small['AIC (papier)'].mean():.2f}  AICc(+états) {small['AICc (+ états)'].mean():.2f}  "
      f"oracle {small['oracle'].mean():.2f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
bins = pd.cut(AC["n"], [0, 20, 40, 60, 100, 200])
gg = AC.groupby(bins)[crit].mean()
for c, col in zip(crit[:-1], P.PAL):
    ax[0].plot(range(len(gg)), gg[c] - gg["AIC (papier)"], "o-", color=col, label=c)
ax[0].set_xticks(range(len(gg)), [str(i) for i in gg.index], rotation=20)
ax[0].axhline(0, color=P.INK, lw=0.8); ax[0].set(title="sMAPE moyen − AIC du papier, par longueur n", xlabel="n", ylabel="Δ sMAPE (< 0 : mieux)"); ax[0].legend(fontsize=7)
cnt = pd.Series([m.split("(")[1].split(",")[1] for m in AC["AICc (+ états):model"]]).value_counts()
cnt0 = pd.Series([m.split("(")[1].split(",")[1] for m in AC["AIC (papier):model"]]).value_counts()
pd.DataFrame({"AIC papier": cnt0, "AICc (+ états)": cnt}).plot.bar(ax=ax[1], color=[P.BLUE, P.ORANGE])
ax[1].set(title="Composante de tendance retenue", xlabel="tendance", ylabel="séries")
save(fig, "nb05_aicc"); plt.show()
''')
md(r'''
### 5b. ETS bagué (Bergmeir, Hyndman & Benítez 2016)
**Procédure.**
1. Box-Cox, avec $\lambda$ de Guerrero borné à $[0,1]$.
2. Décomposition STL robuste si $m>1$ ; sinon tendance loess.
3. *Moving block bootstrap* du reste, avec des blocs de $2m$ (ou 8 si $m=1$).
4. Recomposition, puis Box-Cox inverse : on obtient $B=20$ séries plus l'originale.
5. Algorithme ETS complet (24 modèles, AIC) sur chaque série, puis moyenne (ou médiane) des 21 prévisions.

**Écart à l'article.** $B=20$ au lieu de 100, pour limiter le coût. **Données** : 200 séries M3 (50 par catégorie, graine 0).
''')
code(r'''
G = pd.DataFrame(frame("bagged"))
rows = {}
for cat, g in list(G.groupby("category")) + [("toutes", G)]:
    rows[cat] = {"séries": len(g), "sMAPE ETS": g["ets:smape"].mean(), "sMAPE bagué (moy.)": g["bagged_mean:smape"].mean(),
                 "sMAPE bagué (méd.)": g["bagged_median:smape"].mean(),
                 "MASE ETS (méd.)": g["ets:mase"].median(), "MASE bagué moy. (méd.)": g["bagged_mean:mase"].median(),
                 "p Wilcoxon (sMAPE, moy. vs ETS)": paired_test(g["ets:smape"], g["bagged_mean:smape"])}
T5b = pd.DataFrame(rows).T; display(T5b)
fig, ax = plt.subplots(figsize=(8, 4))
d = (G["bagged_mean:smape"] - G["ets:smape"])
for i, (cat, g) in enumerate(G.groupby("category")):
    dd = (g["bagged_mean:smape"] - g["ets:smape"]).clip(-20, 20)
    ax.boxplot(dd, positions=[i], widths=0.5, showfliers=False)
    ax.scatter(np.full(len(dd), i) + np.random.default_rng(0).normal(0, 0.06, len(dd)), dd, s=6, color=P.BLUE, alpha=0.5)
ax.set_xticks(range(G.category.nunique()), sorted(G.category.unique())); ax.axhline(0, color=P.ORANGE)
ax.set(title="sMAPE(bagué) − sMAPE(ETS) par série (< 0 : le bagging aide)", ylabel="Δ sMAPE")
save(fig, "nb05_bagging"); plt.show()
''')
md(r'''
### 5c. Sélection apprise à partir des caractéristiques (cours AST2, esprit FFORMS / FFORMA)
**Caractéristiques.** 15 caractéristiques, calculées sur l'**apprentissage** seulement : longueur, $m$, CV, asymétrie, aplatissement, ACF(1), ACF(1) des différences, ACF saisonnière, force de la tendance et de la saison (Wang, Smith & Hyndman 2006, sur STL), entropie spectrale, linéarité, courbure, KPSS, part des hausses.

**Étiquette et méta-modèle.**
- L'étiquette est le meilleur des 24 modèles a posteriori, sur le test, regroupé sur les 8 plus fréquents.
- On entraîne une forêt aléatoire (300 arbres, classes équilibrées) en **validation croisée à 5 plis par séries** : une série n'est jamais dans l'apprentissage du méta-modèle qui la prédit.

**Usages.**
- Sélection : on retient le modèle de probabilité maximale.
- Combinaison : moyenne des prévisions pondérée par les probabilités, comme FFORMA.

**Graine** 0.
''')
code(r'''
from ets.features import meta_learning
Ft = get("features")["m3"]["table"]
ML, IMP, TOP = meta_learning(R3, Ft, top_k=8, seed=0)
cols = ["AIC (papier)", "sélection apprise", "combinaison apprise", "oracle (K modèles)", "oracle (tous)"]
rows = {cat: g[cols].mean() for cat, g in ML.groupby("category")}
rows["toutes"] = ML[cols].mean()
T5c = pd.DataFrame(rows).T; display(T5c.round(2))
print("Wilcoxon vs AIC :", {c: f"{paired_test(ML['AIC (papier)'], ML[c]):.2g}" for c in cols[1:3]})
print(f"Exactitude de la classification : {100 * (ML.label == ML.pred).mean():.1f} % (hasard : {100 / len(TOP):.1f} %)")
gap = (ML["AIC (papier)"].mean() - ML["combinaison apprise"].mean()) / (ML["AIC (papier)"].mean() - ML["oracle (tous)"].mean())
print(f"Part de l'écart AIC -> oracle récupérée par la combinaison apprise : {100 * gap:.1f} %")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
IMP.sort_values().plot.barh(ax=ax[0], color=P.BLUE); ax[0].set(title="Importance des caractéristiques (forêt aléatoire, 5 plis)", xlabel="importance (impureté moyenne)")
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(ML.label, ML.pred, labels=TOP, normalize="true")
im = ax[1].imshow(cm, cmap="Blues"); ax[1].set_xticks(range(len(TOP)), [t.replace("ETS", "") for t in TOP], rotation=60, fontsize=7)
ax[1].set_yticks(range(len(TOP)), [t.replace("ETS", "") for t in TOP], fontsize=7); ax[1].set(title="Confusion (normalisée par ligne)", xlabel="prédit", ylabel="meilleur a posteriori")
plt.colorbar(im, ax=ax[1]); save(fig, "nb05_meta"); plt.show()
''')
md(r'''
### Conclusion du §5
- **AICc et décompte des états** (3 003 séries, sans réajustement).
  - **AICc (+ états)** améliore le sMAPE moyen de 13,84 à **13,54** ($p=5\times10^{-5}$), et de 16,32 à 15,81 sur les 504 séries de longueur $n\le20$.
  - Le seul passage à AICc avec le décompte du papier ne change rien ($p=0{,}15$) ; BIC non plus ($p=0{,}94$).
  - C'est le **décompte des états initiaux** qui compte : il pénalise les modèles saisonniers et à tendance sur les séries courtes, comme l'a fait la révision de 2008.
  - Le gain représente 8 % de l'écart à l'oracle (13,84 → 9,90).
- **ETS bagué** (200 séries, $B=20$).
  - **Pas d'amélioration** : sMAPE de 10,78 → 11,27 ($p=0{,}085$), et une dégradation significative sur les mensuelles (11,5 → 13,9, $p=0{,}002$).
  - Écarts avec Bergmeir et al. (2016) : $B=20$ au lieu de 100 ; l'ETS de 2002 (AMSE, AIC) au lieu de `forecast::ets` (MLE, AICc, β ≤ α) ; un λ de Guerrero borné. Sur des séries M3 mensuelles assez lisses, le bootstrap STL ajoute surtout du bruit à l'étape de sélection.
  - Notre test **ne reproduit pas** le gain publié ; nous le signalons tel quel.
- **Sélection apprise** (forêt aléatoire, validation croisée à 5 plis).
  - sMAPE de 13,84 → **13,05** ($p=6\times10^{-19}$) : c'est l'amélioration la plus forte de cette famille.
  - Elle récupère **20 % de l'écart AIC → oracle**, contre 3 % pour les poids d'Akaike (nb04).
  - Le gain est surtout sur les annuelles (18,61 → 17,15) et les trimestrielles (10,30 → 9,22). La classification n'est juste que pour 34 % des séries (hasard : 12,5 %), mais les erreurs se font entre modèles voisins.
  - **Une partie de l'information sur le bon modèle est dans les caractéristiques de la série, et l'AIC ne l'exploite pas.**
- **Limite.** Le méta-modèle est appris sur M3 et évalué sur M3 : son transfert à d'autres domaines n'est pas testé.
''')

# =============================================================================== §6 intervalles
md(r'''
## 6. Famille 4 — intervalles analytiques contre intervalles simulés

**Constat (nb04 §6).** Les intervalles à 95 % du papier, obtenus par simulation avec $\hat\theta$ fixé, couvrent 71 % sur les annuelles et 81 % sur les trimestrielles.

**Littérature.** Hyndman, Koehler, Ord & Snyder (2005) donnent les variances de prévision **analytiques** pour les modèles linéaires (classe 1) et pour une partie des modèles non linéaires.

**Test.**
- Pour chaque série M3 dont le modèle retenu est linéaire à erreur additive : $\hat y_{n+h}\pm1{,}96\,\hat\sigma\sqrt{1+\sum_{j<h}\psi_j^2}$, avec les paramètres du nb02 ; il n'y a aucun réajustement.
- On le compare à l'intervalle simulé du nb02 (PPI, 5 000 trajectoires).
- Si les deux coïncident, la sous-couverture ne vient pas de l'erreur de Monte Carlo : elle vient du modèle et de l'incertitude sur $\theta$ (§2b, nb04 §6.3).
''')
code(r'''
from ets.irf import psi_weights as _psi
rows = []
for r in R3:
    sp = parse_spec(r["best"], r["m"])
    if sp.error != "A" or sp.trend == "M" or sp.seasonal == "M":
        continue
    p = r["models"][r["best"]]["params"]
    pr = ETSParams(alpha=p["alpha"], beta=p.get("beta", 0.0), gamma=p.get("gamma", 0.0), phi=p.get("phi", 1.0))
    f = np.asarray(r["models"][r["best"]]["forecast"])
    v = r["models"][r["best"]]["sigma2"] * np.cumsum(_psi(sp, pr, r["h"]) ** 2)
    lo, hi = f - 1.959964 * np.sqrt(v), f + 1.959964 * np.sqrt(v)
    slo, shi = np.asarray(r["ppi"][0]), np.asarray(r["ppi"][1])
    y = r["y_test"]
    rows.append({"category": r["category"], "couv. analytique": 100 * np.mean((y >= lo) & (y <= hi)),
                 "couv. simulée (nb02)": 100 * np.mean((y >= slo) & (y <= shi)),
                 "rapport des largeurs": np.mean(hi - lo) / np.mean(shi - slo)})
IV = pd.DataFrame(rows)
display(IV.groupby("category").agg(séries=("rapport des largeurs", "size"), **{"couv. analytique": ("couv. analytique", "mean"),
        "couv. simulée (nb02)": ("couv. simulée (nb02)", "mean"), "rapport des largeurs (méd.)": ("rapport des largeurs", "median")}).round(2))
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(IV["rapport des largeurs"].clip(0.8, 1.2), bins=40, color=P.BLUE)
ax.axvline(1, color=P.ORANGE); ax.set(title="Largeur analytique / largeur simulée (modèles linéaires, erreur A)", xlabel="rapport", ylabel="séries")
save(fig, "nb05_intervalles_analytiques"); plt.show()
''')
md(r'''
### Conclusion du §6
- Pour les 753 séries M3 à modèle linéaire et erreur additive, les intervalles analytiques de Hyndman et al. (2005) et les intervalles simulés du nb02 ont **la même largeur** (rapport médian de 1,00) et la même couverture (annuelles : 67,6 % contre 67,2 % ; trimestrielles : 84,4 % contre 84,4 %).
- **La sous-couverture ne vient donc pas de la simulation de Monte Carlo.** Elle vient de ce que l'intervalle conditionne sur $\hat\theta$ et sur le modèle choisi, d'où la correction par le bayésien (§2b) et par le bootstrap avec réestimation (nb04).
- **Côté pratique**, les formules fermées rendent les intervalles environ 1 000 fois plus rapides que les 5 000 trajectoires, pour le même résultat.
''')

# =============================================================================== §7 Monash
md(r'''
## 7. Au-delà de M3 : quatre jeux de l'archive Monash

**Objectif.** Situer l'algorithme de 2002 dans d'autres domaines et face aux méthodes **actuelles** (globales, apprentissage profond), sans entraîner ces dernières : on compare aux MASE **publiés** par Godahewa et al. (2021, forecastingdata.org).

**Données.**

| jeu | domaine | séries | $m$ (ETS) | $h$ | échelle du MASE |
|---|---|---|---|---|---|
| tourism_monthly | tourisme | 366 | 12 | 24 | naïf saisonnier 12 |
| tourism_quarterly | tourisme | 427 | 4 | 8 | naïf saisonnier 4 |
| nn5_weekly | retraits aux distributeurs (finance) | 111 | 1* | 8 | naïf saisonnier 52 |
| traffic_weekly | occupation routière (transport) | 300 tirées parmi 862 (graine 0) | 1* | 8 | naïf saisonnier 52 |

\* Pour l'hebdomadaire, l'ETS est non saisonnier : $m=52$ dépasse la limite pratique de l'ETS (comme `forecast::ets`, limité à $m\le24$). C'est **une limite de la méthode en soi**.

**Méthodes calculées** : ETS (papier : 24 modèles, AMSE, AIC), Theta, ARIMA léger, naïf, naïf saisonnier.

**Méthodes publiées** : SES, Theta, TBATS, ETS, ARIMA, PR, CatBoost, FFNN, DeepAR, N-BEATS, WaveNet, Transformer. Les six dernières sont des modèles **globaux** (un modèle entraîné sur toutes les séries d'un jeu).

**Contrôle.** Notre ligne ETS doit être proche de la ligne ETS publiée. Les écarts attendus viennent de l'AMSE au lieu du MLE, de l'AIC au lieu de l'AICc, et de 24 modèles au lieu de 30.

**Limite de la comparaison.**
- Sur `traffic_weekly`, nous n'utilisons qu'un sous-échantillon : la moyenne n'est pas exactement comparable.
- L'écart-type de la moyenne est indiqué (IC bootstrap) pour juger les écarts.
''')
code(r'''
from ets.paper_tables import MONASH_MASE, MONASH_METHODS
MN = pd.DataFrame(frame("monash"))
ours = {"naive": "naïf (nous)", "snaive": "naïf saisonnier (nous)", "theta": "Theta (nous)", "arima": "ARIMA (nous)", "ets": "ETS papier (nous)"}
tab, ci = {}, {}
for ds, g in MN.groupby("category"):
    col = {}
    for k, lab_ in ours.items():
        v, lo, hi = bootstrap_ci(g[f"{k}:mase"], np.mean)
        col[lab_] = v
        ci[(ds, lab_)] = (lo, hi)
    for mname, val in zip(MONASH_METHODS, MONASH_MASE[ds]):
        col[f"{mname} (publié)"] = val
    tab[ds] = col
T7 = pd.DataFrame(tab); display(T7.round(3))
print("IC95 bootstrap du MASE moyen de notre ETS :", {ds: tuple(np.round(ci[(ds, 'ETS papier (nous)')], 3)) for ds in tab})
print("Échecs par méthode :", {k: int(MN[f"{k}:error"].notna().sum()) if f"{k}:error" in MN else 0 for k in ours})
''')
code(r'''
fig, axs = plt.subplots(1, 4, figsize=(18, 5.5))
for a_, ds in zip(axs, T7.columns):
    s_ = T7[ds].dropna().sort_values()
    cols_ = [P.ORANGE if "ETS papier" in i else (P.AQUA if "(nous)" in i else (P.VIOLET if any(x in i for x in ("CatBoost", "FFNN", "DeepAR", "N-BEATS", "WaveNet", "Transformer")) else P.BLUE)) for i in s_.index]
    a_.barh(range(len(s_)), s_.values, color=cols_)
    a_.set_yticks(range(len(s_)), s_.index, fontsize=7); a_.set(title=ds, xlabel="MASE moyen")
    lo, hi = ci[(ds, "ETS papier (nous)")]
    i0 = list(s_.index).index("ETS papier (nous)")
    a_.errorbar(s_.iloc[i0], i0, xerr=[[s_.iloc[i0] - lo], [hi - s_.iloc[i0]]], color=P.INK, capsize=3)
fig.suptitle("Orange : notre ETS (IC95) ; vert : nos autres calculs ; bleu : méthodes locales publiées ; violet : méthodes globales publiées", fontsize=9)
save(fig, "nb05_monash"); plt.show()
from ets.limits import rank_test
for ds, g in MN.groupby("category"):
    e = g[[f"{k}:mase" for k in ours]].dropna(); e.columns = list(ours)
    rk, p, cd = rank_test(e)
    print(f"{ds:18s} rangs moyens : " + ", ".join(f"{k} {v:.2f}" for k, v in rk.items()) + f"  | Friedman p = {p:.2g}, CD Nemenyi = {cd:.2f}")
''')
md(r'''
### Conclusion du §7
- **Contrôle externe réussi.** Notre réimplémentation de 2002 donne des MASE moyens de 1,541, 1,630, 0,887 et 1,131. Les valeurs ETS publiées par Godahewa et al. sont 1,526, 1,592, 0,911 et 1,125. Les IC95 bootstrap de nos moyennes les contiennent sur les quatre jeux, malgré les différences de protocole (AMSE et AIC contre MLE et AICc).
- **Rang parmi les méthodes publiées.**
  - **tourism_monthly** : notre ETS (1,54) n'est battu que par DeepAR (1,41) et WaveNet (1,48), et fait mieux que N-BEATS (1,57), le Transformer et CatBoost.
  - **tourism_quarterly** : N-BEATS (1,48) est le meilleur. L'ETS (1,63) est proche de DeepAR (1,60) et de PR (1,64).
  - **nn5_weekly** : les modèles globaux sont meilleurs (N-BEATS 0,81, FFNN 0,85) que notre ETS (0,89), qui reste meilleur que WaveNet et le Transformer.
  - **traffic_weekly** : tous sont entre 1,09 et 1,23, sauf le Transformer (1,56). L'ETS (1,13) est dans le peloton.
- **Entre nos méthodes**, avec le test de Friedman et la distance critique de Nemenyi : l'ETS a le meilleur rang moyen sur trois jeux sur quatre. L'écart est significatif contre le naïf partout, et contre le naïf saisonnier sur tourism_monthly. Sur nn5_weekly, aucune différence n'est significative ($p=0{,}53$).
- **Conclusion.**
  - Vingt ans après, l'algorithme de 2002 reste **compétitif avec les réseaux profonds globaux sur des séries de tourisme** (saisonnières, de quelques centaines de points).
  - Il est dépassé sur les jeux **hebdomadaires**, où sa limite $m\le24$ l'oblige à ignorer la saison annuelle (52) et où l'apprentissage entre séries apporte de l'information.
- **Limites.** traffic_weekly est un sous-échantillon de 300 séries ; les méthodes publiées ne sont pas recalculées par nous.
''')

md(r'''
## 8. Synthèse : limites, corrections publiées et résultats de nos tests
| Limite (nb04) | Correction publiée | Notre test | Résultat |
|---|---|---|---|
| chocs toujours permanents, pas de dynamique stationnaire | — (structurel) ; ARIMA | ψ fermés, GIRF, bootstrap | ψ_j → α > 0 : impossible d'imiter un AR stationnaire ; réponses mal identifiées sur séries courtes |
| bornes ad hoc des paramètres | espace admissible, valeurs propres de D (2008) | région ρ(D) < 1 | les bornes du papier sont un sous-ensemble strict |
| innovations autocorrélées | BATS (erreurs ARMA) | ETS + AR | ≈ neutre (7 cas sur 9 non significatifs) ; +1 à 2 points de couverture |
| intervalles trop étroits, queues épaisses | LGT/LSGT bayésien, ADAM | ETS bayésien de Student | couverture des annuelles 70,8 → 86,7 %, meilleur MSIS |
| exogènes, saisons multiples | ETSX, MSTL, TBATS | NYC taxi | MASE 2,61 → 1,90 : 85 % de l'écart à l'ARIMAX comblé |
| positivité | Box-Cox (BATS), Akram et al. (2009) | Box-Cox, Yeo-Johnson | pas de gain ; échec sur la croissance exponentielle |
| sélection instable | AICc + états (2008) | sans réajustement | 13,84 → 13,54 ($p=5\cdot10^{-5}$) |
| sélection instable | bagging (2016) | B = 20 | non reproduit (11,27 contre 10,78) |
| sélection instable | FFORMS / FFORMA | forêt aléatoire, 15 caractéristiques | 13,84 → 13,05, 20 % de l'écart à l'oracle |
| intervalles | formules analytiques (2005) | contre simulation | identiques : la sous-couverture vient de θ et du modèle |
| un seul jeu de données | Monash (2021) | 4 jeux, 1 204 séries | notre ETS ≈ ETS publié ; compétitif avec le profond sur le tourisme, battu en hebdomadaire |
''')
build(C, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notebooks", "05_extensions_et_litterature.ipynb"))
print("ok", len(C))
