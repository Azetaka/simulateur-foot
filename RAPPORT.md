# Rapport : modèle de prédiction des résultats

> Étude menée sur la Ligue 1 (`data/resultats.csv`, championnat `F1`). Les chiffres ne dépendent pas des matchs de la saison 2026-27 ajoutés depuis.

## En bref

Le modèle complet (gradient boosting sur les 16 variables) bat nettement la référence par fréquences, mais **pas** la régression logistique qui n'utilise que `force_dom` et `force_ext`. Sur la saison test 2526, la logistique sur les forces obtient les meilleurs scores. Les variables de forme, de repos et de promotion n'apportent rien de mesurable en plus des notes Elo. Pour le simulateur, je recommande pour l'instant la logistique sur les forces.

## Ce que j'ai fait

1. **Génération des variables** : `variables.construire_table()` produit la table des matchs (1 723 matchs, 28 colonnes). `modele.py` la recalcule en mémoire ; `uv run simulateur-foot variables` l'exporte dans `data/matchs_variables.csv`, ignoré par git.
2. **`modele.py`** : un `HistGradientBoostingClassifier` (scikit-learn) prédit FTR (H, D, A) à partir de `force_dom`, `force_ext`, `promu_dom`, `promu_ext` et des 12 variables de forme et de repos (`VARIABLES` de `variables.py`, côté domicile et côté extérieur).
3. **Découpage** : entraînement sur 2223, 2324 et 2425 (992 matchs), test sur 2526 (306 matchs). Les saisons 2122 et 2627 sont exclues. Les paramètres sont réglés par validation temporelle à l'intérieur de l'entraînement : on apprend sur 2223 et on valide sur 2324, puis on apprend sur 2223+2324 et on valide sur 2425. La grille compte 108 combinaisons et le critère est la log-loss moyenne. Le modèle final est ensuite réentraîné sur les trois saisons. La saison test ne sert qu'une fois, à la fin.
4. **Comparaison** sur 2526 avec deux références, mesurée par la log-loss et le score de Brier, plus un intervalle bootstrap apparié sur les écarts.

Pour tout reproduire : `uv run simulateur-foot modele` (≈ 2 min).

## Résultats

Plus c'est bas, mieux c'est. « Validation » est la log-loss moyenne des deux plis de validation, calculée avant de regarder la saison test.

| Modèle | Validation (log-loss) | Test 2526 log-loss | Test 2526 Brier |
|---|---|---|---|
| Modèle complet (boosting, 16 variables) | 1,0147 | 1,0280 | 0,6113 |
| Réf. 1 : fréquences moyennes (A 33,4 %, D 23,7 %, H 42,9 %) | 1,0712 | 1,0653 | 0,6437 |
| **Réf. 2 : logistique sur force_dom et force_ext** | **1,0083** | **1,0071** | **0,6010** |
| Complément : boosting sur les deux forces seulement | 1,0151 | 1,0181 | 0,6075 |

Écarts appariés du modèle complet par rapport à chaque référence (négatif = le modèle complet fait mieux), avec l'intervalle bootstrap à 95 % sur les 306 matchs :

| Comparaison | Écart de log-loss | Écart de Brier |
|---|---|---|
| contre les fréquences | −0,037 [−0,069 ; −0,005] | −0,032 [−0,055 ; −0,009] |
| contre la logistique sur les forces | +0,021 [−0,005 ; +0,045] | +0,010 [−0,006 ; +0,025] |
| contre le boosting sur les forces | +0,010 [−0,006 ; +0,026] | +0,004 [−0,007 ; +0,014] |

Ce que j'en conclus :

- Le modèle complet est **significativement meilleur que les fréquences**.
- Il est **moins bon que la logistique sur les forces**. L'intervalle frôle zéro, donc on ne peut pas affirmer qu'il est pire, mais rien n'indique qu'il soit meilleur. La validation donnait déjà le même classement avant le test : ce n'est pas un hasard propre à 2526.
- La ligne « complément » isole l'effet des variables à type de modèle égal. Même dans ce cas, ajouter les 14 variables n'améliore rien.
- Paramètres retenus : `learning_rate=0.02`, `max_depth=2`, `max_iter=50`, `min_samples_leaf=20`, soit un modèle très peu complexe. L'importance par permutation sur 2526 est forte pour `force_dom` et `force_ext`, quasi nulle pour les promus et le repos, et parfois négative pour certaines variables de forme.
- Précision (part de résultats les plus probables qui sont justes) : 49 % pour le modèle complet, 51 % pour la logistique. Le nul n'est presque jamais le résultat le plus probable (7 matchs sur 306 pour le modèle complet, aucun pour la logistique). C'est normal en football : le simulateur doit tirer au sort selon les probabilités, pas prendre le résultat le plus probable.

## Choix que j'ai faits

- **Gradient boosting sur histogrammes** : c'est le modèle de scikit-learn qui accepte nativement les valeurs manquantes, sans imputation, conformément à la consigne. Les valeurs manquantes concernent le premier match de chaque club dans la saison (forme et repos). `promu_*` manque aussi, mais seulement en 2122, qui est exclue.
- **Les 16 variables brutes, sans variable construite.** Un arbre exploite mal la différence `force_dom − force_ext`, alors que c'est elle qui compte dans l'Elo. Ajouter cette différence aiderait sans doute le boosting, mais la consigne listait les variables : je n'en ai pas ajouté.
- **Référence 2 = régression logistique multinomiale** sur les deux forces : c'est le modèle simple naturel pour une note Elo, et les deux forces n'ont aucune valeur manquante. J'ai ajouté le boosting sur les forces seules en complément, pour pouvoir comparer à modèle égal.
- **Fréquences calculées sur les saisons d'entraînement**, jamais sur la saison test.
- **Score de Brier multiclasse** = somme sur H, D et A de (probabilité − réalité)², moyennée sur les matchs. Il va de 0 à 2. Certaines définitions divisent par 3 : seule l'échelle change, pas le classement.
- **Grille de réglage étendue** : une première grille plus petite donnait sa meilleure combinaison au bord, du côté le moins complexe. Je l'ai étendue vers des modèles plus simples (`max_depth=1`, moins d'itérations, `learning_rate=0.01`). L'optimum reste le même.
- **Fichiers existants modifiés** : seulement `pyproject.toml` et `uv.lock`, à cause de `uv add scikit-learn` (indispensable). Aucun fichier source existant n'a été modifié et rien n'a été renommé. `modele.py` réutilise `DOSSIER_DATA` (de `force_clubs`) et `VARIABLES` (de `variables`).

## Mise à jour (ménage du dépôt)

La régression logistique de la référence 2 ne convergeait pas : les notes brutes, autour de 1500, bloquaient l'optimiseur à 100 itérations (`ConvergenceWarning`). Elle tourne maintenant sur des notes centrées-réduites (`modele.creer_logistique`). Les chiffres de la référence 2 ont été mis à jour ; ils bougent au troisième chiffre et la conclusion ne change pas. C'est ce modèle qu'utilisent le simulateur et l'interface.

## Doutes

- ~~**Réglage de l'Elo et saison test.**~~ Levé : `reglage_force.py` trie la grille sur l'erreur des saisons de réglage (2223 à 2425), et les paramètres actuels (K=20, avantage 40, promu 1400, retour 0) arrivent premiers sur ce critère. La saison test n'a pas servi à les choisir.
- **Une seule saison test de 306 matchs** : les intervalles sont larges. Les écarts entre le modèle complet et la logistique sont de l'ordre de 0,01 à 0,02 en log-loss, soit à peu près la taille du bruit.
- **Le repos ne compte que les matchs de Ligue 1.** Les coupes et l'Europe manquent, donc `repos` mesure surtout les trêves du calendrier et pas la fatigue réelle. Ce n'est pas surprenant que son importance soit nulle. Corriger cela demanderait une nouvelle source, ce qui était hors périmètre.
- **Les promus** sont déjà pris en compte par l'Elo, qui leur donne une note de départ de 1400. La variable fait donc doublon, d'où son importance nulle.
- **Rodage court** : 2122 est la seule saison de rodage. Le premier pli de validation apprend sur 2223 avec des notes encore en train de converger, ce qui peut pénaliser le réglage.
- **Peu de données pour un boosting** (992 matchs). Un modèle linéaire avec les variables de forme ferait peut-être mieux, mais il faudrait gérer les valeurs manquantes autrement que par imputation (par exemple un modèle à part pour le premier match de chaque club). Je ne l'ai pas tenté.
- Le changement de format du championnat (20 clubs en 2223, 18 ensuite) mélange deux contextes un peu différents dans l'entraînement.

## Mise à jour (écart de buts et modèle de score)

**L'Elo tient compte de l'écart de buts.** La correction après un match est multipliée par 1 + 0,5 × (écart − 1) : un nul ou une victoire d'un but comptent pour 1, deux buts d'écart pour 1,5, trois pour 2, etc. (`force_clubs.POIDS_ECART`, dans la grille de `reglage_force.py`). Vérification par validation temporelle sur les six championnats, avec la logistique sur les forces entraînée sur les saisons précédentes :

| Variante (K = 20) | Log-loss 2324 | Log-loss 2425 | Moyenne validation | Log-loss test 2526 |
|---|---|---|---|---|
| Sans pondération (avant) | 1,0039 | 1,0005 | 1,0022 | 1,0124 |
| Poids 0,25 | 1,0015 | 1,0004 | 1,0009 | 1,0101 |
| **Poids 0,5 (retenu)** | **1,0007** | **1,0011** | **1,0009** | **1,0091** |
| Poids 1,0 | 1,0008 | 1,0030 | 1,0019 | 1,0089 |

Chiffres moyennés sur les six championnats. Le poids a été choisi sur les deux saisons de validation, avant de regarder la saison test ; sur celle-ci, la variante retenue fait mieux que l'ancienne dans les six championnats. Plafonner l'écart à 3 buts n'apporte rien. L'écart reste petit (≈ 0,001 à 0,003 de log-loss), du même ordre que le bruit : c'est une amélioration modeste mais constante.

**Modèle de score.** Deux régressions de Poisson sur les deux notes (buts du club qui reçoit, buts de l'autre) donnent les buts attendus, puis une grille de probabilités par score (`scores.py`). Pour l'issue du match, ce modèle ne bat pas la logistique : sur la saison test, il fait mieux dans quatre championnats et moins bien dans deux, et il sous-estime les nuls. Il n'est donc pas utilisé seul : la grille est **recalée région par région** (défaite, nul, victoire) sur les chances de la logistique. Il sert à afficher les scores probables, à tirer un score dans « Jouer le match », et à tirer l'écart de buts de chaque match simulé, qui alimente la différence de buts (départage) et la mise à jour Elo pondérée.

## Mise à jour (pistes écartées, suivi en direct, projection des joueurs)

**Pistes essayées et écartées.** Réglages choisis sur les saisons de validation, puis mesurés une fois sur 2526, six championnats réunis :

| Variante | Log-loss test | Écart avec le modèle actuel [intervalle à 95 %] |
|---|---|---|
| Modèle actuel | 1,0082 | |
| Recalibration des probabilités (température 1,11) | 1,0067 | −0,0015 |
| Seconde note Elo sur la part de tirs cadrés (K = 20) | 1,0068 | −0,0014 [−0,0052 ; +0,0025] |
| Note unique mêlant résultat et tirs cadrés (40 %) | 1,0070 | −0,0012 |
| Un seul modèle pour les six championnats | 1,0056 | −0,0026 [−0,0062 ; +0,0009] |

Aucun écart ne se distingue du bruit et la part de bons pronostics ne bouge pas (50 %). Les tirs cadrés n'apportent rien de plus que l'Elo pondéré par l'écart de buts. Rien n'a été retenu : ce qui manque au modèle, ce sont des informations absentes des données (blessures, compositions, coupes d'Europe).

**Suivi en direct.** La saison test est une saison passée. `uv run simulateur-foot pronostics` enregistre chaque semaine, dans `data/pronostics.csv`, les chances annoncées pour les matchs à venir, avant qu'ils soient joués ; une annonce n'est jamais réécrite. L'onglet « Le modèle est-il fiable ? » en affiche le bilan au fil de la saison.

**Projection des joueurs.** Prolonger le rythme d'un joueur tel quel surestime les départs canon (9 buts en 10 matchs donnaient 31 buts en fin de saison). Le rythme est maintenant ramené vers la moyenne des joueurs du classement, comme si le joueur avait disputé 10 matchs de plus au rythme moyen (`joueurs.MATCHS_PRUDENCE`), puis ajusté à la difficulté des matchs restants de son club (buts attendus du modèle de score). Le même joueur est projeté à 24 buts. La valeur 10 est un choix raisonnable, pas un réglage mesuré : il faudrait un historique de statistiques de joueurs pour le valider.

## Mise à jour (test du simulateur complet sur les saisons passées)

**Le test.** `uv run simulateur-foot evaluation` (module `evaluation_saisons.py`) se place à la 5e, à la 11e et à la 20e journée des saisons 2324, 2425 et 2526, dans les six championnats. Il ne garde que les matchs joués jusque-là, simule 2 000 fins de saison sur la vraie suite du calendrier, puis compare aux points finaux réels. Les modèles sont réappris à chaque fois sur les seules saisons antérieures : aucun résultat futur n'entre dans la prévision (un test le vérifie). Toutes les méthodes passent par la même interface : l'historique jusqu'au point d'arrêt en entrée, les chances A, D, H des matchs suivants en sortie, éventuellement une série par simulation pour représenter l'incertitude. La simulation et les mesures sont communes.

Quatre mesures, en moyenne sur les clubs :

- **écart** : entre les points prévus (moyenne des simulations) et les points finaux ;
- **annoncé** : l'écart que le modèle croit faire, d'après la dispersion de ses propres simulations ;
- **dans 80 %** et **dans 95 %** : part des clubs dont les points finaux tombent dans la fourchette « 8 fois sur 10 » (quantiles 10 % à 90 %), puis 95 %. Un modèle honnête y met 80 % et 95 % des clubs.

**Point de départ (six championnats, 344 clubs-saisons par journée).**

| Méthode | Journée | Écart | Annoncé | Dans 80 % | Dans 95 % |
|---|---|---|---|---|---|
| Sans les clubs (fréquences A, D, H) | 5 | 11,4 | 5,8 | 51 % | 71 % |
| Elo, notes figées | 5 | 7,6 | 5,4 | 67 % | 83 % |
| **Elo évolutif (simulateur actuel)** | 5 | **7,6** | 7,6 | 81 % | 95 % |
| Sans les clubs | 11 | 9,4 | 5,2 | 58 % | 74 % |
| Elo, notes figées | 11 | 6,1 | 4,8 | 72 % | 88 % |
| **Elo évolutif (simulateur actuel)** | 11 | **6,1** | 6,4 | 83 % | 95 % |
| Sans les clubs | 20 | 6,5 | 4,2 | 64 % | 82 % |
| Elo, notes figées | 20 | 4,7 | 3,9 | 72 % | 90 % |
| **Elo évolutif (simulateur actuel)** | 20 | **4,7** | 4,6 | 81 % | 95 % |

En Ligue 1 seule, à la 11e journée : écart de 5,6 points, 94 % des clubs dans la fourchette à 95 %.

**Ce que ça dit.**

- L'écart de 6,1 points à la 11e journée est confirmé.
- Le simulateur de l'application **n'est pas trop sûr de lui** : ses fourchettes contiennent 81 à 83 % des clubs (80 % attendus) et 95 % (95 % attendus). Ce sont les **notes figées** qui le seraient : à la 11e journée, 12 % des clubs sortent de leur fourchette à 95 %, et 17 % à la 5e journée. Faire évoluer les notes pendant la simulation suffit à corriger les fourchettes, sans changer les points prévus.
- L'écart annoncé par les notes figées (4,8 points à la 11e journée) mesure à peu près la part due au seul hasard des matchs restants, si l'on connaissait exactement la force de chaque club. Le reste, environ 1,3 point, vient de l'incertitude sur ces forces : c'est ce qu'une meilleure méthode peut espérer réduire, pas davantage.
- Le défaut à corriger est donc la **précision** des points prévus, pas la largeur des fourchettes. Une nouvelle méthode devra faire baisser l'écart tout en gardant ses fourchettes honnêtes.

**Limites.** Les réglages Elo (K, avantage du terrain, poids de l'écart de buts) ont été choisis sur ces mêmes saisons, ce qui avantage un peu Elo dans la comparaison. Trois saisons, c'est peu : les écarts entre méthodes devront être comparés club par club, avec un intervalle de confiance, avant de conclure.

## Mise à jour (Dixon-Coles)

**Le modèle** (`dixon_coles.py`). Chaque club a une attaque et une défense ; les buts de chaque équipe suivent une loi de Poisson, avec un avantage du terrain et la correction de Dixon et Coles sur les scores 0-0, 1-0, 0-1 et 1-1. Estimation par maximum de vraisemblance, avec :

- un poids exp(−ξ × ancienneté) par match, pour que les vieux matchs comptent moins ;
- une pénalité ridge (écart-type σ) qui ramène attaques et défenses vers la moyenne : sans elle, un club qui n'a joué que cinq matchs aurait des paramètres extrêmes ;
- un **effet « nouveau venu »** en attaque et en défense, appris sur les nouveaux venus des saisons passées de chaque championnat. Sans lui, les promus partaient du niveau moyen et étaient surestimés de 4 points à la 5e journée. Un décalage fixe ne convenait pas : en Ligue 2, une partie des nouveaux venus descend de Ligue 1 et ils étaient au contraire sous-estimés. Appris en Ligue 1 : −0,31 en attaque, −0,12 en défense (en log des buts) ;
- un **réglage automatique de ξ et σ** : avant chaque prévision, on les essaie sur la saison précédente, coupée au même nombre de journées, et on garde ceux qui prédisent le mieux ses matchs restants. Un réglage fixe choisi sur 2223 (ξ = 0,004) s'est révélé trop court en début de saison : 2223 n'a qu'une saison d'historique, elle ne ressemblait pas aux saisons testées.

Deux variantes passent par le test : paramètres figés au point d'arrêt, et paramètres tirés à chaque simulation dans leur loi d'incertitude (approximation de Laplace).

**Résultats (six championnats, saisons 2324 à 2526).**

| Méthode | Écart J5 | J11 | J20 | Dans 80 % (J5 / J11 / J20) | Dans 95 % |
|---|---|---|---|---|---|
| Elo évolutif (actuel) | 7,61 | 6,12 | 4,71 | 81 / 83 / 81 % | 95 / 95 / 95 % |
| Dixon-Coles, figé | 7,89 | 6,10 | 4,61 | 65 / 73 / 76 % | 83 / 88 / 91 % |
| Dixon-Coles + incertitude | 7,93 | 6,12 | 4,62 | 77 / 82 / 82 % | 92 / 95 / 93 % |

Écart de Dixon-Coles + incertitude avec Elo évolutif, club par club, intervalle à 95 % (tirage des 18 couples championnat-saison) : +0,31 [−0,11 ; +0,78] à la 5e journée, 0,00 [−0,20 ; +0,21] à la 11e, −0,09 [−0,22 ; +0,04] à la 20e.

**Ce que ça dit.**

- **Dixon-Coles ne fait pas mieux qu'Elo** : aucune différence ne se distingue du hasard. Il est un peu derrière en début de saison et un peu devant à la 20e journée, ce qui va dans le sens attendu (plus de paramètres, donc plus de matchs nécessaires), sans plus.
- Séparer attaque et défense n'apporte donc rien de mesurable sur les points finaux. L'Elo pondéré par l'écart de buts capte déjà l'essentiel.
- Comme Elo, Dixon-Coles a besoin de son incertitude pour des fourchettes honnêtes : figé, il laisse 12 à 17 % des clubs hors de la fourchette à 95 %. L'incertitude d'estimation (Laplace) corrige presque tout, sans faire évoluer les forces pendant la saison.
- Ce résultat reste utile pour la suite : Rue et Salvesen, c'est Dixon-Coles avec des forces qui évoluent dans le temps. S'il fait mieux, ce sera grâce à la dynamique, pas à la séparation attaque-défense.

## Mise à jour (Rue et Salvesen)

**Le modèle** (`rue_salvesen.py`). La structure de Dixon-Coles (attaque et défense par club, buts selon une loi de Poisson), mais l'attaque et la défense de chaque club suivent un **mouvement brownien** : entre deux matchs espacés de Δt jours, elles bougent au hasard avec une variance τ² × Δt. Le modèle sait donc à quel point il connaît chaque club, et que cette connaissance s'use avec le temps (trêve d'été comprise).

**Estimation.** Rue et Salvesen utilisent un échantillonneur MCMC, trop lent pour tourner à chaque prévision (il aurait fallu le faire tourner dans la tâche GitHub et enregistrer les tirages). On utilise à la place un **filtre bayésien approché** : on parcourt les matchs dans l'ordre, chaque club a une loi normale sur (attaque, défense), sa variance grandit entre deux matchs, et chaque résultat la met à jour (approximation de Laplace). Les liens entre clubs créés par chaque match sont oubliés, comme dans Glicko. Le filtre tourne en 0,2 seconde sur cinq saisons : il peut tourner dans l'application, sans fichier de tirages.

**Réglages, choisis sur le seul historique.** τ², la variance de départ P0 et le niveau de départ des nouveaux venus (attaque, défense) sont ceux dont le filtre prédit le mieux les matchs passés, chacun avant de le voir, championnat par championnat. En Ligue 1, τ² ≈ 1·10⁻⁴ par jour : la force d'un club bouge d'environ 0,17 (en log des buts) sur une saison. Le niveau de départ des nouveaux venus ne peut pas être repris de Dixon-Coles : il s'y confond avec la force propre des clubs qui ne restent qu'une saison et en sort trop proche de 0. Repris tel quel, il surestimait les promus de 3 points à la 5e journée.

**Prévision.** À chaque simulation, on tire la force de chaque club au point d'arrêt, puis sa trajectoire jusqu'à chacun de ses matchs restants : un club en forme le reste d'un match à l'autre dans une même simulation, et l'incertitude grandit avec l'éloignement du match.

**Résultats (six championnats, saisons 2324 à 2526).**

| Méthode | Écart J5 | J11 | J20 | Dans 80 % (J5 / J11 / J20) | Dans 95 % |
|---|---|---|---|---|---|
| Elo évolutif (actuel) | 7,61 | 6,12 | 4,71 | 81 / 83 / 81 % | 95 / 95 / 95 % |
| Dixon-Coles + incertitude | 7,93 | 6,12 | 4,62 | 77 / 82 / 82 % | 92 / 95 / 93 % |
| **Rue-Salvesen** | **7,71** | **5,96** | **4,50** | 82 / 85 / 83 % | 96 / 97 / 94 % |

Écart de Rue-Salvesen avec Elo évolutif, club par club, intervalle à 95 % : +0,09 [−0,17 ; +0,37] à la 5e journée, −0,16 [−0,34 ; +0,03] à la 11e, −0,22 [−0,33 ; −0,10] à la 20e.

**Ce que ça dit.**

- **Rue-Salvesen est la meilleure des trois méthodes**, mais de peu : à égalité avec Elo en début de saison, meilleur ensuite, nettement à la 20e journée. Le gain (0,2 point) est loin du 1,3 point qui sépare Elo du hasard pur : l'essentiel de l'écart restant vient du hasard des matchs et de ce qui manque aux données (blessures, transferts, entraîneurs).
- Comme Dixon-Coles sans dynamique ne faisait pas mieux qu'Elo, le gain vient du mouvement des forces et de leur incertitude, pas de la séparation attaque-défense.
- Ses fourchettes sont honnêtes, un peu larges à la 11e journée (85 % des clubs dans la fourchette à 80 %).

**Prudence.** Deux choix de construction ont été guidés par des diagnostics sur les saisons de test : le niveau de départ des nouveaux venus (Dixon-Coles et Rue-Salvesen) et le réglage automatique de Dixon-Coles sur la saison précédente. Les valeurs elles-mêmes sont choisies sans voir ces saisons, mais ces corrections n'auraient pas été cherchées sans elles. Le suivi en direct de la saison 2627 (pronostics enregistrés avant les matchs) dira si l'avantage tient.

## Mise à jour (intégration de Rue et Salvesen dans l'appli)

L'appli utilise désormais Rue et Salvesen pour tout : probabilités des matchs, grille des scores, simulation de fin de saison, pronostics enregistrés chaque semaine et onglet Fiabilité. Le module `prevision.py` fait le lien entre le modèle et l'interface.

- La « note Elo » affichée est remplacée par un **niveau en buts** : buts marqués moins buts encaissés par match face à un adversaire moyen, sur terrain neutre. Paris SG est à environ +1,5 aujourd'hui ; l'avantage du terrain vaut environ 0,24 but.
- La simulation de fin de saison tire, pour chaque saison simulée, une trajectoire des forces (elles continuent d'évoluer pendant les matchs restants). L'option « Tenir compte de l'incertitude sur les forces » peut être coupée pour comparer.
- Le modèle est réglé une fois par championnat au chargement de l'appli (quelques secondes), puis mis en cache.
- L'ancien modèle Elo (`force_clubs.py`, `prediction.py`, `scores.py`) reste dans le dépôt : il sert de référence à `uv run simulateur-foot evaluation` et aux commandes en ligne existantes.
