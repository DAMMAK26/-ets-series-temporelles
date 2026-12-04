import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbtools import SETUP, build

C = []
md = lambda s: C.append(("md", s))   # noqa: E731
code = lambda s: C.append(("code", s))  # noqa: E731

md(r'''
# 06 — Estimation en ligne de l'ETS (« limites 3 »)

**Question.**
- L'algorithme du papier est **hors ligne** : on estime les 24 modèles sur toute la série, on choisit par AIC, puis on prévoit.
- Que se passe-t-il quand les données arrivent **une à une** et que le processus peut changer ?
- Peut-on mettre à jour les paramètres, **changer de modèle en cours de route**, et réagir à une rupture ? Sous quelles hypothèses, et avec quel gain ?

**Plan.**
- **A.** Formalisation du problème et hypothèses.
- **E1.** Mise à jour récursive des paramètres (maximum de vraisemblance récursif) contre réestimation sur fenêtre.
- **E2.** Changement de modèle en ligne : experts, filtre forward d'un HMM sur l'indice du modèle (DMA, Fixed-Share), Viterbi.
- **E3.** Réestimation déclenchée par un détecteur de rupture (CUSUM, BOCPD).

Les calculs sont dans `code/ets/online.py` et `code/ets/detection.py`, avec un cache dans `results/online/`. Les figures vont dans `rapport/figures/nb06_*.png`.
''')
code(SETUP)

md(r'''
## A. Formalisation

### A.1 Ce qui est déjà en ligne : l'état
Le modèle à innovations du papier s'écrit
$$y_t = h(x_{t-1};\theta) + k(x_{t-1};\theta)\,\varepsilon_t,\qquad x_t = f(x_{t-1};\theta)+g(x_{t-1};\theta)\,\varepsilon_t .$$
- **Il n'y a qu'une seule source d'erreur.** Sachant $(\theta,x_0)$, on a $\varepsilon_t=(y_t-h(x_{t-1}))/k(x_{t-1})$, donc **$x_t$ est une fonction déterministe de $y_{1:t}$**. Dans le vocabulaire du cours AST3, c'est un filtre de Kalman *dégénéré* : la variance de l'état sachant le passé est nulle.
- Conséquences :
  - le filtrage est exact, récursif et coûte $O(\dim x)$ par pas ;
  - le lissage (sachant le futur) n'apporte rien sur $x_t$ sachant $x_0$ (voir le nb07) ;
  - **toute la difficulté en ligne porte sur $\theta$, sur le modèle et sur les ruptures.**
- Par contraste, le modèle structurel à plusieurs sources d'erreur, $\ell_t=\ell_{t-1}+\eta_t$ et $y_t=\ell_t+\epsilon_t$, a une variance d'état non nulle : son filtre de Kalman doit propager $P_{t\mid t}$. À l'état stationnaire, il donne le **même prédicteur** que A,N,N, avec un $\alpha$ fonction du rapport signal sur bruit $q=\sigma_\eta^2/\sigma_\epsilon^2$.

### A.2 Paramètres en ligne : maximum de vraisemblance récursif (RML)
- On minimise $\sum_t e_t(\theta)^2$ en ligne. Le gradient de $e_t$ demande la **sensibilité** $S_t=\partial x_t/\partial\theta$, propagée récursivement (cas linéaire : $x_t=Fx_{t-1}+g e_t$, $e_t=y_t-w'x_{t-1}$) :
$$S_t = F S_{t-1} + (\partial F)\,x_{t-1} + (\partial g)\,e_t - g\,\psi_t',\qquad \psi_t = -\frac{\partial e_t}{\partial\theta}=S_{t-1}'w + (\partial w)'x_{t-1}.$$
- Pas de Gauss-Newton (Ljung & Söderström 1983) :
$$R_t=R_{t-1}+\gamma_t(\psi_t\psi_t'-R_{t-1}),\qquad \theta_t=\Pi_\Theta\!\left[\theta_{t-1}+\gamma_t R_t^{-1}\psi_t e_t\right].$$
- **Hypothèses.**
  - **$\theta$ constant et gain décroissant** $\gamma_t=1/(t+t_0)$ : il y a convergence presque sûre vers un minimiseur local de l'erreur de prédiction, si $\sum\gamma_t=\infty$, $\sum\gamma_t^2<\infty$ (Robbins-Monro), si le système est stable, c'est-à-dire si $D=F-gw'$ a son rayon spectral $<1$ (nb05 §1), et si $\theta$ est identifiable.
  - **$\theta$ variable** : on prend un **gain constant** $\gamma$, ce qui revient à un oubli exponentiel de mémoire $\approx1/\gamma$. C'est un compromis biais-variance : on suit la dérive, mais $\theta_t$ reste bruité.
  - $\Pi_\Theta$ est la projection sur les bornes, qui garde la récursion stable.
- **Alternatives.**
  - Réestimation complète sur une fenêtre glissante ou croissante tous les $k$ pas, à chaud. Son coût est celui d'une optimisation complète.
  - État augmenté $(x_t,\theta_t)$ avec un filtre de Kalman étendu ou un filtre particulaire (Liu & West 2001) : cités, non testés.
- **Littérature.**
  - Trigg & Leach (1967) : $\alpha$ adaptatif par signal de suivi.
  - Taylor (2004) : lissage exponentiel à transition douce, $\alpha_t$ fonction logistique des erreurs passées.

### A.3 Modèle en ligne : HMM sur l'indice du modèle
- On introduit $K$ modèles candidats et une variable cachée $s_t\in\{1..K\}$, une **chaîne de Markov** de matrice de transition $A$. Chaque modèle $k$ fournit une densité prédictive $p_k(y_t\mid y_{1:t-1})$, gaussienne de moyenne $\mu_{k,t}$ et de variance suivie par moyenne mobile exponentielle.
- Les **poids** $w_{k,t}=P(s_t=k\mid y_{1:t})$ suivent exactement la **récursion forward** du cours AST3 :
$$w^{-}_{t}=A' w_{t-1},\qquad w_{k,t}\propto w^{-}_{k,t}\;p_k(y_t\mid y_{1:t-1}).$$
- Selon le choix de $A$ :

| choix de $A$ | méthode | hypothèse |
|---|---|---|
| $A=I$ | moyenne bayésienne de modèles (statique) | un seul vrai modèle, qui ne change jamais |
| $A=(1-a)I+\frac{a}{K-1}(\mathbf 1\mathbf 1'-I)$ | **Fixed-Share** (Herbster & Warmuth 1998) | le modèle change avec probabilité $a$ par pas |
| $w^{-}\propto w^{\lambda}$ | **DMA** (Raftery, Kárný & Ettler 2010) | oubli exponentiel des performances passées |

- **Viterbi** donne la suite de modèles la plus probable, c'est-à-dire une segmentation en régimes. Le **regret** est l'excès de perte par rapport au meilleur modèle fixe a posteriori.
- **Hypothèses.**
  - Les $K$ experts tournent tous en parallèle : le coût est multiplié par $K$.
  - Chaque expert garde son propre état. Il n'y a pas de transfert d'état au basculement ; ce serait nécessaire si l'on ne faisait tourner qu'un modèle à la fois.

### A.4 Ruptures et réestimation
- Sous le modèle, les innovations normalisées $z_t$ sont iid $\mathcal N(0,1)$. Une rupture du processus devient une rupture de la loi de $z_t$.
- **CUSUM** (Page 1954) : $S^{\pm}_t=\max(0,S^{\pm}_{t-1}\pm z_t-k)$, alarme si $S^\pm_t>h$. Avec $k=0{,}5$ et $h=5$, la durée moyenne avant une fausse alarme vaut environ 465.
- **BOCPD** (Adams & MacKay 2007) : loi a posteriori de la longueur du régime en cours, avec une vraisemblance de Student (a priori Normal-Gamma).
- À l'alarme, on estime le début $\hat\tau$ de la rupture. On **attend** d'avoir 30 observations après $\hat\tau$, puis on relance l'algorithme complet du papier sur $y_{\hat\tau:t}$.
''')

# ------------------------------------------------------------------- E1
md(r'''
## E1. Mise à jour récursive des paramètres

**Protocole.**
- Modèles A,N,N et A,A,N, avec $T=600$, $n_0=100$ et $\sigma=1$.
- Trois scénarios pour $\theta_t$ :
  - **constant** : $\alpha=0{,}3$ et $\beta=0{,}2$ ;
  - **dérive** linéaire : $\alpha$ de 0,2 à 0,7, $\beta$ de 0,1 à 0,4 ;
  - **saut** à $T/2$ entre les mêmes valeurs.
- 30 séries par cas, graines 7000 à 7029.
- Toutes les méthodes partent de l'estimation par MV sur $y_{1:n_0}$ :
  - RML à gain décroissant ;
  - RML à gain constant $\gamma=0{,}02$ ;
  - réestimation tous les 25 pas sur une fenêtre glissante de 150 points ;
  - réestimation sur une fenêtre croissante ;
  - $\theta$ figé ;
  - **oracle** : vrais $\theta_t$.
- **Mesures** sur $t>n_0$ : erreur quadratique moyenne à un pas **rapportée à l'oracle**, erreur absolue moyenne sur $\theta$, temps de calcul.
''')
code(r'''
E1 = frame("rml")
rows = []
for r in E1:
    for meth, v in r["summary"].items():
        rows.append({"modèle": r["model"], "scénario": r["scenario"], "seed": r["seed"], "méthode": meth,
                     "MSE / oracle": v["mse"] / r["summary"]["oracle"]["mse"], "erreur θ": v["theta_err"], "temps (s)": v["time"]})
D1 = pd.DataFrame(rows)
meths = ["theta figé", "fenêtre croissante", "fenêtre glissante (150)", "RML décroissant", "RML constant (0.02)", "oracle"]
tab = D1.groupby(["modèle", "scénario", "méthode"])["MSE / oracle"].mean().unstack()[meths]
display(tab.round(3))
display(D1.groupby(["modèle", "scénario", "méthode"])["erreur θ"].mean().unstack()[meths[:-1]].round(3))
display(D1.groupby("méthode")["temps (s)"].median().round(3).to_frame("temps médian par série (s)"))
from ets.limits import paired_test
for (mo, sc), g in D1.groupby(["modèle", "scénario"]):
    a = g[g.méthode == "RML constant (0.02)"].set_index("seed")["MSE / oracle"]
    b = g[g.méthode == "fenêtre glissante (150)"].set_index("seed")["MSE / oracle"]
    c = g[g.méthode == "theta figé"].set_index("seed")["MSE / oracle"]
    print(f"{mo} {sc:8s}  RML const vs fenêtre : p = {paired_test(a, b):.2g} ;  RML const vs figé : p = {paired_test(a, c):.2g}")
''')
code(r'''
fig, axs = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
for i, mo in enumerate(("A,N,N", "A,A,N")):
    for j, sc in enumerate(("constant", "drift", "jump")):
        r = [x for x in E1 if x["model"] == mo and x["scenario"] == sc][0]
        a_ = axs[i, j]
        tt = np.arange(len(r["y"]))
        for meth, c in zip(meths, [P.INK2, P.SKY, P.AQUA, P.VIOLET, P.ORANGE, P.INK]):
            th = r["methods"][meth]["theta"][:, 0]
            a_.plot(tt, th, color=c, lw=2.5 if meth == "oracle" else 1.3, ls="--" if meth == "oracle" else "-", label=meth)
        a_.axvline(r["n0"], color=P.INK2, ls=":", lw=1)
        a_.set(title=f"{mo} — θ {sc} : trajectoire de α̂_t", ylabel="α", ylim=(0, 1))
axs[0, 0].legend(fontsize=7, ncol=2); axs[1, 1].set_xlabel("t")
save(fig, "nb06_e1_trajectoires"); plt.show()
fig, ax = plt.subplots(figsize=(11, 4))
sub = D1[D1.méthode != "oracle"]
grp = sub.groupby(["scénario", "méthode"])["MSE / oracle"]
m_ = grp.mean().unstack()[meths[:-1]]
lo_ = grp.apply(lambda v: bootstrap_ci(v, np.mean)[1]).unstack()[meths[:-1]]
hi_ = grp.apply(lambda v: bootstrap_ci(v, np.mean)[2]).unstack()[meths[:-1]]
x = np.arange(len(m_))
for k, (meth, c) in enumerate(zip(meths[:-1], [P.INK2, P.SKY, P.AQUA, P.VIOLET, P.ORANGE])):
    ax.bar(x + (k - 2) * 0.16, m_[meth] - 1, 0.16, bottom=1, color=c, label=meth,
           yerr=[m_[meth] - lo_[meth], hi_[meth] - m_[meth]], capsize=2)
ax.axhline(1, color=P.INK); ax.set_xticks(x, m_.index); ax.set(title="MSE à un pas / MSE de l'oracle (IC95 bootstrap, A,N,N et A,A,N)", ylabel="rapport")
ax.legend(fontsize=8, ncol=3); save(fig, "nb06_e1_mse"); plt.show()
''')
md(r'''
### Conclusion de E1
- **θ constant.** Toutes les méthodes sont à 1 à 4 % de l'oracle, sans différence significative ($p\ge0{,}3$). RML décroissant et fenêtre croissante estiment le mieux θ (erreur 0,04-0,05) : c'est le régime de Robbins-Monro.
- **θ variable : le gain constant gagne.** RML à $\gamma=0{,}02$ :
  - dérive de A,A,N : MSE de 1,034 × l'oracle, contre 1,072 pour la fenêtre glissante et 2,99 pour θ figé ;
  - saut de A,A,N : 1,153, contre 1,500 et **8,68** ;
  - toutes ces comparaisons sont significatives ($p<10^{-8}$).

  C'est le compromis biais-variance attendu : une mémoire d'environ 50 pas suit la dérive, au prix d'un θ un peu plus bruité quand θ est constant.
- **Le gain décroissant cesse de suivre** : il est conçu pour converger, et après un saut sa mémoire est trop longue (1,42 sur le saut de A,A,N).
- **Coût.** Un pas de RML coûte $O(p\dim x)$, et une série complète environ 0,17 s en Python pur, comme 20 réoptimisations sur fenêtre. Le RML met pourtant θ à jour **à chaque pas**, et son coût ne dépend pas de la longueur de l'historique.
- **Le modèle à tendance est le plus sensible** : θ figé coûte ×8,7 sur A,A,N contre ×1,45 sur A,N,N, car une erreur sur β se cumule dans la pente.
- **Limites.** Gradient fermé seulement pour les modèles linéaires (A,N,N, A,A,N) ; $\gamma$ fixé a priori ; projection simple sur les bornes au lieu de la région admissible.
''')

# ------------------------------------------------------------------- E2
md(r'''
## E2. Changement de modèle en ligne : experts et HMM

**Protocole.**
- **Séries simulées.** Niveau local, A,N,N avec $\alpha=0{,}2$ et $\sigma=1$, sur $T=400$ points. La **structure change** à $t_0=200$ :
  - `season` : une saison sinusoïdale d'amplitude $4\sigma$ apparaît ($m=12$) ;
  - `trend` : une pente de $0{,}15\sigma$ par pas apparaît ;
  - `damp` : une pente présente jusqu'à $t_0$ s'éteint.
- 20 séries par cas, graines 8000 à 8019.
- **Experts** : 8 modèles (A,N,N ; A,A,N ; A,D,N ; A,N,A ; A,A,A ; A,D,A ; M,N,N ; M,N,M). Chacun est estimé par MV sur $y_{1:100}$ puis **réestimé tous les 50 pas** sur l'histoire disponible, et sa variance est suivie par moyenne mobile exponentielle ($\lambda=0{,}98$).
- **Combinaisons** (poids *prédictifs*, connus avant $y_t$) : AIC figé (modèle choisi sur $y_{1:100}$), moyenne bayésienne, Fixed-Share ($a=0{,}01$), DMA ($\lambda=0{,}98$), resélection par AIC tous les 25 pas sur une fenêtre de 100.
- **Mesures** : MSE à un pas après $t_0$, et **regret** sur $t>100$ (excès de MSE par rapport au meilleur expert fixe a posteriori).
- **Séries réelles** : 40 M3 mensuelles et 40 hospital. Les experts démarrent à mi-série ; on mesure le MASE à un pas sur la seconde moitié (apprentissage + test).
''')
code(r'''
E2 = frame("experts")
rows = []
for r in E2:
    for k, v in r["summary"].items():
        rows.append({"cas": r["kind"], "seed": r["seed"], "méthode": k, **v})
D2 = pd.DataFrame(rows)
order2 = ["AIC figé (hors ligne)", "AIC sur fenêtre (100, tous les 25)", "moyenne bayésienne", "DMA (lambda=0.98)", "Fixed-Share (a=0.01)"]
display(D2.groupby(["cas", "méthode"])["mse_post"].mean().unstack()[order2].round(3))
display(D2.groupby(["cas", "méthode"])["regret"].mean().unstack()[order2].round(3))
for cas, g in D2.groupby("cas"):
    a = g[g.méthode == "Fixed-Share (a=0.01)"].set_index("seed")["mse_post"]
    for other in ("AIC figé (hors ligne)", "moyenne bayésienne", "AIC sur fenêtre (100, tous les 25)"):
        b = g[g.méthode == other].set_index("seed")["mse_post"]
        print(f"{cas:7s} Fixed-Share vs {other:36s}: p = {paired_test(a, b):.2g}")
''')
code(r'''
r = [x for x in E2 if x["kind"] == "season"][0]
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
tt = np.arange(len(r["y"]))
ax[0].plot(tt, r["y"], color=P.INK, lw=1); ax[0].axvline(r["t0"], color=P.PINK, ls="--")
ax[0].set(title="Série « season » : une saison apparaît à t0 = 200", ylabel="y")
W = r["W_fixed_share"]
ax[1].stackplot(tt, np.nan_to_num(W).T, labels=r["names"], colors=P.PAL[:len(r["names"])], alpha=0.85)
ax[1].axvline(r["t0"], color=P.INK, ls="--"); ax[1].set(title="Poids a posteriori des experts (Fixed-Share, a = 0.01) = filtre forward du HMM", ylabel="poids")
ax[1].legend(fontsize=7, ncol=8, loc="upper left")
vit = r["viterbi"]
ok = vit >= 0
ax[2].scatter(tt[ok], vit[ok], s=6, color=P.ORANGE, label="Viterbi (suite de modèles la plus probable)")
ch = r["window_choice"]
ax[2].scatter(tt[ch >= 0], ch[ch >= 0] + 0.2, s=6, color=P.BLUE, label="resélection AIC sur fenêtre")
ax[2].set_yticks(range(len(r["names"])), r["names"]); ax[2].axvline(r["t0"], color=P.INK, ls="--")
ax[2].set(title="Modèle « actif »", xlabel="t"); ax[2].legend(fontsize=8)
save(fig, "nb06_e2_poids"); plt.show()
fig, ax = plt.subplots(figsize=(10, 4))
for cas, c in zip(("season", "trend", "damp"), P.PAL):
    rr = [x for x in E2 if x["kind"] == cas]
    err = {k: np.mean([(x["y"] - x["preds"][k]) ** 2 for x in rr], axis=0) for k in ("AIC figé (hors ligne)", "Fixed-Share (a=0.01)")}
    sm = lambda v: pd.Series(v).rolling(15, min_periods=1).mean()
    ax.plot(sm(err["AIC figé (hors ligne)"]), color=c, ls="--", lw=1)
    ax.plot(sm(err["Fixed-Share (a=0.01)"]), color=c, lw=1.8, label=f"{cas} (trait plein : Fixed-Share ; tirets : AIC figé)")
ax.axvline(200, color=P.INK, ls=":"); ax.set(xlim=(100, 400), title="Erreur quadratique à un pas moyennée sur 20 séries (moyenne mobile 15)", xlabel="t", ylabel="e²")
ax.legend(fontsize=8); save(fig, "nb06_e2_erreurs"); plt.show()
''')
code(r'''
ER = pd.DataFrame(frame("experts_real"))
cols = ["AIC figé (hors ligne)", "moyenne bayésienne", "DMA (lambda=0.98)", "Fixed-Share (a=0.01)"]
tab = ER.groupby("category")[cols].median()
display(tab.round(3).assign(séries=ER.groupby("category").size()))
for c in cols[1:]:
    print(f"{c:22s} vs AIC figé : p = {paired_test(ER['AIC figé (hors ligne)'], ER[c]):.2g} ; "
          f"part des séries où il gagne : {100 * (ER[c] < ER['AIC figé (hors ligne)']).mean():.0f} %")
''')
md(r'''
### Conclusion de E2
- **Séries simulées** (20 par cas). Fixed-Share et DMA ont un **regret quasi nul** : −0,006 à +0,028, c'est-à-dire qu'ils suivent le meilleur expert fixe a posteriori. L'AIC figé a un regret de 0,11 à 0,85.
  - Après l'apparition d'une saison, la MSE passe de 4,21 (AIC figé) à **3,00** (Fixed-Share).
  - Fixed-Share bat significativement l'AIC figé, la moyenne bayésienne et la resélection par AIC sur fenêtre dans les trois cas ($p\le0{,}012$).
- **La moyenne bayésienne statique ($A=I$) réagit trop lentement.** Ses poids, accumulés avant $t_0$, doivent être « désappris » ; l'hypothèse « un seul vrai modèle pour toujours » est fausse ici. Autoriser des transitions (Fixed-Share) ou de l'oubli (DMA) corrige ce défaut, et les deux donnent des résultats presque identiques.
- **La resélection par AIC sur fenêtre** fait mieux que l'AIC figé, mais moins bien que les poids. Elle bascule de façon discrète et en retard (fenêtre de 100), et l'AIC sur 100 points reste instable (nb04).
- **Séries réelles** (40 M3 mensuelles et 40 hospital, seconde moitié de chaque série). Fixed-Share bat l'AIC figé sur **74 % des séries** ($p=10^{-5}$), mais le gain médian est modeste : de 0,744 à 0,735 et de 0,550 à 0,540. Sur des séries sans changement net de structure, la combinaison en ligne gagne surtout comme **combinaison**.
- **Viterbi** est peu informatif ici. Avec $a=0{,}01$, il préfère un chemin presque constant : sur l'exemple de la figure, il retient M,N,M tout du long, parce que ce modèle explique très bien l'après-rupture et que changer coûte $\log a$. Sur les 20 séries « season », il retient un modèle saisonnier 53 % du temps avant $t_0$ (les modèles sont alors indiscernables) et 100 % à partir de $t_0+50$. **Les poids filtrés sont plus lisibles que le chemin MAP**. Le poids de Fixed-Share sur les modèles saisonniers dépasse 0,5 en médiane **17 pas** après $t_0$ (14,5 pas pour l'apparition de la tendance).
- **Hypothèses à retenir.** Les $K$ experts tournent en parallèle (coût ×8). Les poids ne sont des probabilités a posteriori que si les densités prédictives sont bien calibrées (variance suivie par EWMA).
''')

# ------------------------------------------------------------------- E3
md(r'''
## E3. Réestimation déclenchée par une rupture

**Protocole.**
- Séries A,N,N et A,A,N du tableau 17, avec $n=240$ et une rupture à $t_0=144$ (0,6 n) :
  - `level_shift` : saut de niveau de $4s$ ;
  - `trend_break` : pente $0{,}3s$ par pas ;
  - `season_appears` : saison d'amplitude $2{,}5s$, $m=12$ ;
  - `var_jump` : bruit additionnel d'écart-type $2s$.

  Ici $s$ est l'écart-type des différences avant la rupture. 20 séries par cas, graines 9000 à 9019.
- Démarrage à $n_0=84$ avec l'algorithme complet du papier.
- **Politiques comparées** :
  - jamais ;
  - resélection périodique tous les 25 pas ;
  - à chaque pas (paramètres) avec resélection tous les 25 pas ;
  - **CUSUM** ;
  - **BOCPD** ($1/\lambda=1/100$).

  Les deux dernières ne relancent la resélection qu'après une alarme, une fois 30 points accumulés après la rupture estimée.
- **Mesures** : MAE à un pas après $t_0$ (échelle du MASE), retard de détection, fausses alarmes (avant $t_0$), nombre de réestimations, temps.
''')
code(r'''
E3 = frame("triggered")
rows = []
for r in E3:
    for k, v in r["policies"].items():
        rows.append({"scénario": r["scenario"], "base": r["base"], "seed": r["seed"], "politique": k,
                     **{kk: v[kk] for kk in ("mae_pre", "mae_post", "n_fits", "time", "delay", "false_alarms")}})
D3 = pd.DataFrame(rows)
pols = ["jamais", "périodique (25)", "à chaque pas", "CUSUM", "BOCPD"]
ref = D3[D3.politique == "jamais"].set_index(["scénario", "base", "seed"])["mae_post"]
D3["MAE post / jamais"] = D3.apply(lambda r: r["mae_post"] / ref.loc[(r["scénario"], r["base"], r["seed"])], axis=1)
display(D3.groupby(["scénario", "politique"])["MAE post / jamais"].mean().unstack()[pols].round(3))
display(D3.groupby("politique")[["n_fits", "time"]].mean().loc[pols].round(2))
det = D3[D3.politique.isin(["CUSUM", "BOCPD"])]
display(det.groupby(["scénario", "politique"]).agg(**{"détection (%)": ("delay", lambda v: 100 * v.notna().mean()),
        "retard médian": ("delay", "median"), "fausses alarmes / série": ("false_alarms", "mean")}).round(2))
for sc, g in D3.groupby("scénario"):
    a = g[g.politique == "CUSUM"].set_index(["base", "seed"])["mae_post"]
    b = g[g.politique == "jamais"].set_index(["base", "seed"])["mae_post"]
    c = g[g.politique == "à chaque pas"].set_index(["base", "seed"])["mae_post"]
    print(f"{sc:15s} CUSUM vs jamais p = {paired_test(a, b):.2g} ; CUSUM vs à chaque pas p = {paired_test(a, c):.2g}")
''')
code(r'''
fig, axs = plt.subplots(2, 2, figsize=(15, 7.5)); axs = axs.ravel()
for a_, sc in zip(axs, ("level_shift", "trend_break", "season_appears", "var_jump")):
    r = [x for x in E3 if x["scenario"] == sc and x["base"] == "ETS(A,N,N)"][0]
    tt = np.arange(len(r["y"]))
    a_.plot(tt, r["y"], color=P.INK, lw=1, label="y")
    for pol, c in (("jamais", P.INK2), ("CUSUM", P.ORANGE), ("BOCPD", P.AQUA)):
        a_.plot(tt, r["policies"][pol]["mu"], color=c, lw=1.2, label=f"prévision à un pas — {pol}")
        for al in r["policies"][pol]["alarms"]:
            a_.axvline(al, color=c, ls=":", lw=1)
    a_.axvline(r["t0"], color=P.PINK, lw=2, alpha=0.5)
    a_.set(title=f"{sc} (rose : rupture ; pointillés : alarmes)", xlim=(r["n0"], len(tt)))
axs[0].legend(fontsize=7); save(fig, "nb06_e3_exemples"); plt.show()
fig, ax = plt.subplots(figsize=(9, 5))
agg = D3.groupby(["scénario", "politique"]).agg(r=("MAE post / jamais", "mean"), f=("n_fits", "mean")).reset_index()
mk = dict(zip(pols, ["o", "s", "^", "D", "P"]))
for (sc, g), c in zip(agg.groupby("scénario"), P.PAL):
    for _, row in g.iterrows():
        ax.scatter(row.f, row.r, color=c, marker=mk[row.politique], s=60)
    ax.plot([], [], color=c, label=sc)
for pol, m_ in mk.items():
    ax.scatter([], [], color=P.INK2, marker=m_, label=pol)
ax.set_xscale("log"); ax.axhline(1, color=P.INK, lw=0.8)
ax.set(title="Compromis coût / précision des politiques de réestimation", xlabel="réestimations par série (log)", ylabel="MAE après rupture / politique « jamais »")
ax.legend(fontsize=8, ncol=2); save(fig, "nb06_e3_compromis"); plt.show()
''')
code(r'''
# BOCPD : loi a posteriori de la longueur de régime (une série « season_appears »)
from ets.detection import bocpd, online_innovations
from ets.estimation import fit_ets
r = [x for x in E3 if x["scenario"] == "var_jump" and x["base"] == "ETS(A,N,N)"][0]
f0 = fit_ets(r["y"][:r["n0"]], parse_spec("A,N,N") if False else __import__("ets").parse_spec("A,N,N"), method="mle")
z, _, _ = online_innovations(r["y"], f0, r["n0"])
bo = bocpd(z[r["n0"]:], hazard=1 / 100)
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
tt = np.arange(r["n0"], len(r["y"]))
ax[0].plot(tt, z[r["n0"]:], color=P.INK, lw=0.8); ax[0].axvline(r["t0"], color=P.PINK, lw=2, alpha=0.5)
ax[0].set(title="Innovations normalisées z_t (var_jump)", ylabel="z")
RL = bo["RL"][:120]
ax[1].imshow(np.log(RL + 1e-12), aspect="auto", origin="lower", cmap="Greys", extent=[tt[0], tt[-1], 0, RL.shape[0]], vmin=-12, vmax=0)
ax[1].plot(tt, bo["rmap"], color=P.ORANGE, lw=1.2, label="longueur de régime MAP")
ax[1].axvline(r["t0"], color=P.PINK, lw=2, alpha=0.5); ax[1].set(title="BOCPD : log P(r_t | z_1:t)", xlabel="t", ylabel="longueur de régime r_t"); ax[1].legend()
save(fig, "nb06_e3_bocpd"); plt.show()
''')
md(r'''
### Conclusion de E3
- **Une rupture n'appelle pas toujours une réestimation.**
  - Sur un saut de niveau, la politique « jamais » est déjà bonne, et CUSUM/BOCPD font même un peu moins bien (1,03-1,04 ; $p=0{,}61$). L'ETS **absorbe** les sauts de niveau par construction : c'est le rôle de $\alpha$. Réestimer sur 30 points après la rupture ajoute de la variance.
  - Il en va de même pour la rupture de pente modérée (CUSUM 1,00, $p=0{,}95$).
- **Elle sert quand la structure change.**
  - Apparition d'une saison : CUSUM ramène la MAE à 0,77 × celle de « jamais » ($p=6\times10^{-8}$), avec 2,9 réestimations par série en moyenne.
  - La resélection périodique (0,72) ou à chaque pas (0,70) fait encore mieux, mais avec 7 et 157 réestimations par série.
- **Détecteurs.**
  - BOCPD a très peu de fausses alarmes (0,05 par série contre 0,52 pour CUSUM) et détecte instantanément les sauts de niveau (retard médian nul).
  - Il manque les ruptures de pente (15 % de détection) : un changement lent de la moyenne des innovations ressemble à du bruit sous un modèle de Student.
  - CUSUM détecte 92 à 95 % des ruptures de structure, avec un retard de 5 à 15 pas.
- **Compromis** (figure) : en coût et en précision, la resélection périodique tous les 25 pas domine. Le déclenchement par rupture n'est intéressant que si chaque réestimation coûte cher (sélection parmi 24 modèles, données haute fréquence) ou si les ruptures sont rares.
- **Limites.** Ruptures uniques et franches ; politiques non réglées (seuils, délai de 30 points).

## Synthèse du notebook 06
| Question | Réponse expérimentale | Hypothèse clé |
|---|---|---|
| Peut-on estimer θ en ligne ? | oui : RML à gain constant, à 3-15 % de l'oracle même après un saut, contre ×8,7 pour θ figé | système stable (ρ(D) < 1), θ lentement variable |
| Peut-on changer de modèle en ligne ? | oui : HMM sur l'indice du modèle (Fixed-Share/DMA), regret ≈ 0, gagne sur 74 % des séries réelles | experts parallèles, densités prédictives calibrées |
| Faut-il réestimer après une rupture ? | seulement pour un changement de structure (saison) ; sauts de niveau et de pente absorbés par l'ETS | taille d'échantillon après la rupture suffisante (≥ 30) |

**Bilan.** L'état de l'ETS est déjà en ligne (une seule source d'erreur, donc un filtre exact). La limite « hors ligne » du papier porte sur θ et sur le choix du modèle, et ces deux limites se lèvent sans perte de précision : récursion de Gauss-Newton pour θ, filtre forward d'un HMM pour le modèle. Le second est **la solution naturelle à l'instabilité de la sélection** du nb04 : au lieu de choisir une fois pour toutes, on combine et on laisse les données déplacer les poids.
''')
build(C, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notebooks", "06_estimation_en_ligne.ipynb"))
print("ok", len(C))
