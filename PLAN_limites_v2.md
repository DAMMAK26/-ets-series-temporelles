# Plan v2 de la partie « Limites » — intégration de la littérature et des nouvelles expériences

Rédigé le 04/12/2026. **Réalisé** : voir les notebooks 05 à 07 et rapport/rapport_complet.tex (synthèse dans code/fiche_technique.txt, section 12). Rapport à rendre le 13/12, oral le 14 ou 15/12.
Point de départ : `rapport/rapport.tex` (8 pages ; 10 autorisées) et le notebook 04.

## Principe

Chaque famille de limites suit le même schéma en trois temps :

1. **Constat** : ce que nos expériences montrent. C'est déjà rédigé ; on le **resserre**.
2. **Littérature** : qui a identifié cette limite et comment elle a été corrigée après 2002 (2 à 4 lignes, références).
3. **Notre test** : l'amélioration ou l'expérience nouvelle, dans le notebook 05, avec un chiffre-clé.

Message d'ensemble à faire passer : *plusieurs limites que nous mesurons sont celles que les auteurs ont eux-mêmes corrigées
ensuite (MLE, AICc, β ≤ α, bornes admissibles, tendance M exclue). Notre analyse retrouve donc l'évolution de la
méthode, puis nous testons les extensions publiées hors de M3.*

Légende : ✅ déjà fait (nb04 / rapport) · 🆕 à faire (nb05) · 📚 littérature seulement (pas de calcul)

---

## 3. Limites de la méthode — nouvelle structure

### 3.0 Protocole (inchangé, resserré)
- ✅ Données : M3 (200 séries), santé (178 séries), MASE médian, test de Wilcoxon.
- 🆕 Ajouter une ligne : « nous étendons la comparaison à N domaines de l'archive Monash (§3.6) ».

### 3.1 Famille 1 — Hypothèses statistiques
- ✅ **Constat** : tests sur les résidus M3 ; tableau `tab:hyp` (queues épaisses, AR(1), rupture de variance).
- 📚 **Littérature** :
  - innovations non gaussiennes (Laplace, Gamma, log-normale) : ADAM, Svetunkov (2023) ;
  - ETS robuste aux valeurs aberrantes : Gelper, Fried & Croux (2010) ;
  - paramètres variant dans le temps : Taylor (2004), *smooth transition ES*.
- 🆕 **Notre test** : **ETS + AR sur les résidus** (version simple des erreurs ARMA de BATS), refait sur le
  scénario « AR(1), ρ = 0,6 » du tableau `tab:hyp`. Chiffre visé : % de modèle correct et MASE avant/après.

### 3.2 Famille 2 — La classe de modèles ETS
- ✅ **Constat** : équivalence avec ARIMA ; stress test `tab:stress` ; comparaison `tab:compare` ; figure des rangs ; NYC taxi.
- 🆕 **Réponses impulsionnelles** (nouveau paragraphe et une figure) :
  - modèles linéaires : c_j = w' F^{j-1} g ; un choc ETS est **permanent** (racine unitaire) ;
  - figure : réponse de l'ETS retenu contre celle du vrai AR(2) ⇒ explication théorique de l'échec de l'ETS sur l'AR(2) et l'EEG ;
  - vérification : réponse de A,A,N = réponse d'ARIMA(0,2,2) ;
  - modèles multiplicatifs : réponse impulsionnelle généralisée par simulation (Koop, Pesaran & Potter, 1996), illustrée sur une série
    santé (scénario « choc de 3σ ») ; bandes de confiance par le bootstrap du §6.3 du nb04 ;
  - précision : c'est une réponse à une *innovation*, pas un effet causal.
- 📚 **Littérature** :
  - erreurs ARMA, Box-Cox, saisonnalités multiples : **BATS/TBATS**, De Livera, Hyndman & Snyder (2011) ;
  - doubles et triples saisonnalités : Taylor (2003, 2010), Gould et al. (2008) ;
  - variables exogènes : ETSX, Hyndman et al. (2008, ch. 9) ;
  - séries liées : ETS vectoriel, de Silva, Hyndman & Snyder (2010).
- 🆕 **Notre test** :
  - **NYC taxi au pas de 30 min** avec MSTL + ETS ou TBATS (m = 48 et 336), puis ETSX avec l'indicatrice « jour atypique » ;
  - à comparer aux chiffres actuels : ARIMAX 1,79, ETS 2,61, naïf saisonnier 2,04.

### 3.3 Positivité
- ✅ **Constat** : tableau `tab:pos`, ε tronqué.
- 📚 **Littérature** : Akram, Hyndman & Ord (2009) ; ETS sur Box-Cox (BATS) ; modèles pour comptages
  (Snyder, Ord & Beaumont, 2012 ; iETS, Svetunkov & Boylan).
- 🆕 **Notre test (optionnel)** : ETS sur Box-Cox avec λ estimé, qui généralise la translation et le log ;
  ajouter une ligne au tableau `tab:pos`.

### 3.4 Famille 3 — Estimation et sélection
- ✅ **Constat** : tableau `tab:proc` ; « pile ou face » de l'AIC ; holdout ; multistart ; β ≤ α ; bornes.
- 📚 **Littérature** (aucun calcul, un paragraphe) :
  - **la révision des auteurs** : MLE au lieu de l'AMSE, AICc, tendance M exclue par défaut, β ≤ α
    (Hyndman & Khandakar, 2008 ; Hyndman et al., 2008) ⇒ nos résultats du nb03 et du `tab:proc` **la justifient** ;
  - **bornes** : espace admissible, Hyndman, Akram & Archibald (2008) ⇒ notre résultat sur les bornes relâchées ;
  - **AMSE** : rétrécissement des estimateurs multi-horizons, Svetunkov, Kourentzes & Killick (2023)
    ⇒ explique l'écart AMSE/MLE du nb03 ;
  - **combinaison** : poids d'Akaike, Kolassa (2011). C'est **déjà testé** (colonne « combinaison Akaike » : 3 % de l'écart à l'oracle) ;
  - **sélection apprise** : FFORMS (Talagala et al.) et FFORMA (Montero-Manso et al., 2020) ;
  - pas de choix de tendance : CES, Svetunkov, Kourentzes & Ord (2022).
- 🆕 **Notre test** : les deux méthodes qui traitent l'**incertitude de modèle** au lieu de la sélection :
  - **ETS bagué** (Bergmeir, Hyndman & Benítez, 2016) ;
  - **MAPA / agrégation temporelle** (Kourentzes et al., 2014).
  Les ajouter comme colonnes du `tab:proc`, sur un sous-échantillon de 200 séries M3.
  Interprétation : Petropoulos, Hyndman & Bergmeir (2018).

### 3.5 Famille 4 — Évaluation
- ✅ **Constat** : sMAPE contre MASE ; couverture ; bootstrap avec réestimation.
- 📚 **Littérature** : intervalles analytiques, Hyndman, Koehler, Ord & Snyder (2005) ; MSIS (métrique de M4).
- 🆕 Une phrase qui relie au §3.2 : la variance de prévision vaut σ²(1 + Σ c_j²), donc les intervalles trop étroits
  viennent de c_j estimés avec θ̂ fixé. On peut ajouter le CRPS dans le benchmark du §3.6.

### 3.6 🆕 NOUVEAU — Au-delà de M3 : autres domaines et références actuelles
- **Données** : archive Monash, même format `.tsf` que M3. Un ou deux jeux par domaine :
  tourisme (*tourism monthly / quarterly*), énergie (*electricity weekly* ou *solar weekly*), transport (*traffic weekly*),
  nature (*sunspot* ou *river flow*), économie (*NN5 weekly* ou *FRED-MD*). Santé : déjà fait.
- **Comparaison 1 (sans entraînement)** : nos MASE ETS contre les **MASE publiés** par Godahewa et al. (2021)
  pour ETS, ARIMA, Theta, TBATS, CatBoost, FFNN, DeepAR, N-BEATS, WaveNet et Transformer. Notre ETS doit retrouver
  leur ligne ETS, ce qui sert de contrôle.
- **Comparaison 2** : nos améliorations (ETS + AR, MSTL-ETS, ETS bagué) sur les mêmes jeux.
- **Comparaison 3 (optionnelle, plutôt pour l'oral)** : Chronos-Bolt tiny en zero-shot sur 200 à 500 séries.
  ⚠ Installer torch : **demander avant**, RAM.
- **Évaluation** : MASE, MSIS ou CRPS, Friedman–Nemenyi (diagramme des rangs comme `fig:ranks`).
- **Message attendu** : carte « où l'ETS reste compétitif / où il décroche » (séries agrégées contre haute fréquence et
  intermittentes) et quelle extension comble l'écart.

### 3.7 Synthèse (tableau de la conclusion, élargi)
Ajouter une colonne « Correction dans la littérature » et une colonne « Notre test » :

| Famille | Limite | Correction publiée | Notre test | Résultat |
|---|---|---|---|---|
| Hypothèses | autocorrélation, rupture de variance | BATS (ARMA), ADAM, robuste | ETS + AR résidus | 🆕 |
| Classe | chocs permanents, pas d'exogène ni de multi-saisonnalité | TBATS, ETSX | réponses impulsionnelles, MSTL-ETS, ETSX NYC | 🆕 |
| Positivité | exclusion des modèles M | Akram et al. 2009, Box-Cox, comptages | translation, log ✅, Box-Cox 🆕 | |
| Procédure | sélection instable, bornes, AMSE | MLE + AICc, bornes admissibles, Kolassa, bagging, MAPA | β ≤ α ✅, bornes ✅, Akaike ✅, bagging et MAPA 🆕 | |
| Évaluation | intervalles trop étroits | intervalles analytiques 2005, MSIS | bootstrap avec réestimation ✅ | |
| Domaines | — | Monash, M4, GIFT-Eval | benchmark Monash 🆕 | |

### Conclusion
Ajouter des perspectives : ES-RNN (Smyl, 2020), modèles globaux, LGT/SGT bayésiens, ADAM, ETS vectoriel.

---

## Budget de pages (cible : 10 pages)

| Ajout | Place |
|---|---|
| Paragraphes « littérature » (5 × 3 lignes) | ~0,5 p |
| Réponses impulsionnelles + figure | ~0,6 p |
| Tests d'amélioration (ETS + AR, MSTL/ETSX, bagging/MAPA) | ~0,5 p (colonnes ajoutées aux tableaux existants) |
| §3.6 Monash (1 tableau + 1 figure des rangs) | ~0,7 p |
| Synthèse élargie + références (+12 entrées) | ~0,4 p |
| **Total** | **~2,7 p** |

Il manque environ 0,7 page. Pistes pour gagner de la place :
- fusionner `tab:hyp` dans le texte (garder 3 chiffres) ;
- réduire `tab:pos` à 4 lignes ;
- passer la figure NYC en demi-largeur, ou la remplacer par celle du MSTL-ETS ;
- resserrer la section 2 (« La méthode en bref »).

---

## Notebook 05 — `05_extensions_et_autres_domaines.ipynb`

Même règle que le nb04 : chaque partie est mise en cache dans `results/extensions/` et lancée depuis un terminal hors de VS Code,
**un seul processus à la fois**.

| Partie | Contenu | Coût estimé |
|---|---|---|
| `irf` | réponses impulsionnelles linéaires et généralisées, bootstrap | faible |
| `resid_ar` | ETS + AR sur les résidus (scénarios simulés + M3 200) | faible |
| `nyc_mstl` | MSTL-ETS, TBATS, ETSX sur NYC au pas de 30 min | moyen (séries longues) |
| `bagging_mapa` | ETS bagué et MAPA, 200 séries M3 | moyen (≈ 20 à 50 ajustements par série) |
| `monash` | 5 à 6 jeux Monash, ETS et méthodes du cours + améliorations | moyen à lourd → sous-échantillonner |
| `chronos` (option) | Chronos-Bolt tiny, zero-shot | lourd en RAM → demander avant |

Nouveaux modules dans `code/ets/` : `irf.py`, `extensions.py` (ETS + AR, ETS bagué, MAPA, ETSX, MSTL-ETS) ;
étendre `datasets.py` pour Monash. Mettre à jour `fiche_technique.txt` (ce qui vient de `statsforecast` ou `statsmodels`
et ce qui est écrit à la main).

---

## Calendrier proposé

| Dates | Tâche |
|---|---|
| 04–05/12 | `irf` + `resid_ar` (faibles) ; vérification des références en ligne |
| 06–07/12 | `monash` (téléchargement, contrôle contre la ligne ETS publiée, comparaison) |
| 08/12 | `bagging_mapa`, `nyc_mstl` |
| 09–10/12 | rédaction des §3.1 à 3.7, nouvelle synthèse, compression à 10 pages |
| 11/12 | relecture avec le binôme, mise à jour de la fiche technique |
| 12/12 | slides (+ Chronos si le temps le permet) ; marge |
| 13/12 | dépôt |

## Références à vérifier avant d'entrer dans le rapport (année, revue, volume, pages)
Taylor 2003 ; Hyndman, Koehler, Ord & Snyder 2005 ; Hyndman, Akram & Archibald 2008 ; Hyndman & Khandakar 2008 ;
De Livera, Hyndman & Snyder 2011 ; Gould et al. 2008 ; Taylor 2004, 2010 ; Kolassa 2011 ; Bergmeir, Hyndman & Benítez 2016 ;
Petropoulos, Hyndman & Bergmeir 2018 ; Kourentzes, Petropoulos & Trapero 2014 ; Athanasopoulos et al. 2017 ;
Svetunkov, Kourentzes & Killick 2023 ; Svetunkov, Kourentzes & Ord 2022 ; Svetunkov 2023 (ADAM) ;
Snyder, Ord & Beaumont 2012 ; de Silva, Hyndman & Snyder 2010 ; Gelper, Fried & Croux 2010 ;
Montero-Manso et al. 2020 ; Talagala et al. ; Smyl 2020 ; Koop, Pesaran & Potter 1996 ; Ansari et al. 2024 (Chronos).
