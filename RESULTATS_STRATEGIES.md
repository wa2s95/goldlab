# Quatre familles d'entrée, et une probabilité directionnelle

Réponse à la demande : « fais le meilleur bot, et donne-moi les données
pertinentes plus un pourcentage de chance que ça monte ou descende ».

**Résumé.** `RESULTATS.md` rejetait la stratégie Fibonacci sans pouvoir dire si
le problème venait d'elle ou de l'actif. Trois familles d'entrée
structurellement différentes ont été ajoutées et mesurées sur la même
machinerie : **les quatre échouent hors régime**, sans exception. Un prédicteur
de direction calibré a été construit : son *Brier Skill Score* est **négatif sur
les trois régimes**, c'est-à-dire qu'il fait moins bien qu'annoncer le taux de
base. La piste H1/H4 — la seule que les données soutenaient — a été testée sur
13,6 ans réunis (§9) : le mécanisme est confirmé, `donchian` devient la seule
famille positive, mais son avantage repose sur 2025-2026 après **trois années
négatives consécutives**. En chemin, **trois défauts silencieux** du pipeline
ont été trouvés et corrigés — dont deux qui fabriquaient de la performance.

---

## 1. Ce qui a été ajouté

| Module | Rôle |
|---|---|
| `goldlab/strategies.py` | registre de stratégies d'entrée interchangeables, schéma commun |
| `goldlab/research.py` | socle partagé : résolveur vectorisé, segments, repositionnement des barrières |
| `goldlab/proba.py` | probabilité directionnelle calibrée + mesure de sa fiabilité |
| `research_entries.py` | balayage comparatif des familles, choix sur TRAIN puis gel |
| `predict_direction.py` | rapport « données pertinentes » + « % de hausse » |
| `tests/test_strategies.py` | garde-fous anti-fuite, **paramétrés sur tout le registre** |
| `tests/test_research.py` | équivalence stricte résolveur rapide ↔ référence |
| `tests/test_stats.py` | calibration des tests statistiques eux-mêmes |
| `tests/test_proba.py` | pièges de la cible directionnelle |
| `data.resample_ohlc` | agrégation M15 → H1/H4, horodatage au début de bougie |
| `tests/test_resample.py` | agrégation, causalité, et croissance de l'ATR en √T |

Les tests passent de 68 à **122**. Toute stratégie ajoutée au registre est
automatiquement soumise à l'ensemble des garde-fous, sans action manuelle —
un garde-fou qu'il faut penser à brancher finit toujours par ne pas l'être.

## 2. Les quatre familles

Choisies pour être structurellement opposées, pas pour couvrir un catalogue :

| famille | pari |
|---|---|
| `donchian` | achète l'**extension** — le mouvement continue |
| `meanrev` | achète le **retour à la moyenne** — l'écart se referme |
| `ma_pullback` | achète le **repli dans la tendance**, sans ZigZag |
| `fib` | référence historique, à battre |

Si les quatre échouent, la conclusion ne porte plus sur une stratégie mais sur
l'actif et son niveau de coûts.

## 3. Protocole

Identique à `SCALPING.md` : grille balayée et gagnant choisi **uniquement sur
TRAIN** (2022-04 → 2024-10), puis configuration **figée** et mesurée sur TEST
(2024-11 → 2026-07, jamais consulté pendant le choix) et sur deux régimes
entièrement différents (2013-2020, 2021).

342 configurations : 19 jeux de paramètres d'entrée × 18 jeux de sortie.
Grilles délibérément petites — chaque configuration essayée est payée
définitivement en puissance statistique.

## 4. Résultat : les quatre familles échouent hors régime

Espérance en R par trade, configuration choisie sur TRAIN puis figée.

| famille | train | **TEST** | 2013-2020 | 2021 |
|---|---|---|---|---|
| `donchian` (n=96, ADX≥20, cap 1,5 ATR, rr 3, 8 h) | −0,013 | **+0,084** | −0,144 | −0,220 |
| `fib` (k=3, 0.786, cap 3 ATR, rr 3, 24 h) | +0,074 | **+0,098** | −0,137 | −0,131 |
| `ma_pullback` (50/200, SL 1 ATR, rr 3, 8 h) | −0,067 | **−0,098** | −0,297 | −0,220 |
| `meanrev` (n=48, z=2,5, ADX≤25, SL 1 ATR, rr 2, 8 h) | +0,128 | **−0,206** | −0,364 | −0,271 |

`meanrev` est l'illustration parfaite du sur-apprentissage : **meilleure de
toute la grille sur le train** (+0,128 R), elle s'effondre à −0,206 sur le
segment TEST et à −0,364 sur 2013-2020. Le t-stat sur le train valait 1,44 —
en dessous de 2, donc du bruit, et le bruit ne se rejoue pas.

### Verdict statistique (Deflated Sharpe Ratio, sur TEST)

| famille | n | SR/trade | seuil du hasard | DSR |
|---|---|---|---|---|
| `donchian` | 739 | +0,052 | 0,139 | 0,007 |
| `fib` | 987 | +0,057 | 0,139 | 0,004 |
| `ma_pullback` | 1316 | −0,060 | 0,139 | 0,000 |
| `meanrev` | 186 | −0,156 | 0,139 | 0,000 |

Aucune ne franchit 0,95. Le Sharpe par trade attendu **par pur hasard** après
342 essais vaut 0,139 — supérieur à ce que la meilleure obtient réellement.

## 5. Le confondant du spread, mesuré

Les segments hors régime affichaient un `coût/risque` de 0,10 à 0,24 contre
0,014 à 0,037 sur 2022-2026. Ce n'est pas un effet de régime : le fichier MT5
porte une colonne de spread réelle (**6 points médians**), les fichiers
Dukascopy n'en ont pas et retombent sur l'hypothèse forfaitaire de **25
points**. On facturait donc 4 × le spread hors régime.

Espérance en R selon le spread supposé :

| famille | segment | 6 pts | 15 pts | 25 pts | 35 pts |
|---|---|---|---|---|---|
| `donchian` | 2013-2020 | −0,044 | −0,094 | −0,144 | −0,191 |
| `fib` | 2013-2020 | −0,047 | −0,091 | −0,137 | −0,180 |
| `meanrev` | 2013-2020 | −0,213 | −0,291 | −0,364 | −0,427 |

**À coûts égaux, le signe ne change pas.** L'hypothèse de spread expliquait
environ les deux tiers de l'écart hors régime, mais aucune famille ne devient
positive. La conclusion de `RESULTATS.md` tient ; son **amplitude** était
surestimée, et les tableaux de ce fichier devraient le préciser.

## 6. La probabilité directionnelle

`predict_direction.py` produit une probabilité de hausse calibrée par
régression isotonique, sur des échantillons **disjoints** (un tous les
`horizon` barres, sinon les intervalles de confiance sont faux d'un facteur 6),
avec purge et embargo entre entraînement et test.

Le chiffre seul ne veut rien dire. Ce qui compte est le **Brier Skill Score** :
le gain face à la simple annonce du taux de base.

| segment | horizon | taux de base | BSS calibré |
|---|---|---|---|
| 2022-2026 | 8 h | 54,6 % | **−0,009** |
| 2013-2020 | 8 h | 50,2 % | **−0,008** |
| 2021 | 8 h | 53,5 % | **−0,047** |
| 2022-2026 | 2 h | 52,8 % | **−0,010** |
| 2013-2020 | 2 h | 50,1 % | **−0,003** |

**BSS négatif partout.** Le modèle fait moins bien que d'annoncer « il monte
54 % du temps » en permanence. Aucun réglage de seuil ne corrigera ça : il n'y
a pas d'information à seuiller.

### Le piège du taux de base

Le seuil de rentabilité d'un pari directionnel vaut
`0,5 + coût / (2 × mouvement)` = **52,41 %** (14 points de coût, ATR médian de
290 points). Sur 2022-2026 le modèle dépasse ce seuil **85 % du temps** — ce
qui semble excellent. C'est un mirage : l'or y monte 54,6 % du temps, donc
annoncer « hausse » en permanence franchit déjà le seuil sans aucune
compétence. C'est la **dérive du marché haussier**, et elle ne se rejoue pas.
Le script imprime désormais les deux mesures, dont l'écart au taux de base.

### Données pertinentes

Classement des features par gain de split, à lire comme « ce que le modèle
regarde », **pas** comme « ce qui prédit » — le BSS ci-dessus tranche, pas ce
tableau :

`hurst`, `htf_vol`, `upper_wick`, `ret_4`, `vol_of_vol`, `adx`, `body_ratio`,
`range_pos`, `z_4`, `ret_48`.

La dominance de `hurst` (persistance vs retour à la moyenne) et de `htf_vol`
(volatilité 4 h) est cohérente : le modèle identifie correctement le **régime**.
Il n'en tire simplement aucune direction exploitable.

## 7. Trois défauts silencieux corrigés

Ce sont les résultats les plus réutilisables de ce travail, parce qu'ils
faussaient les mesures sans jamais lever d'erreur.

### a. `htf_vol` était NaN 71 % du temps → remplacé par 0,0

`resample("4h")` crée une bougie pour chaque intervalle du calendrier,
week-ends compris, où l'or ne cote pas. Ces bougies valent NaN, et
`rolling(20)` (3,3 jours) englobait presque toujours un week-end : un seul NaN
suffit à annuler toute la fenêtre. `htf_vol` était NaN **70,9 %** du temps et
`htf_slope` **23,3 %**.

L'effet était invisible parce que `model.py` applique `np.nan_to_num(nan=0.0)` :
le méta-labeleur recevait « volatilité = 0 » pour « valeur manquante », sur la
majorité des barres. Correction dans `features.py` (`.dropna()` avant le
rolling) : les barres exploitables passent de **29,1 % à 99,7 %**.

> **Conséquence, désormais traitée** (2026-08-10) : les résultats de
> méta-labeling de `RESULTATS.md` avaient été produits avec cette feature
> dégradée. Recalcul à protocole identique, seules les features changeant :
>
> | mode | avant | après | référence sans filtre |
> |---|---|---|---|
> | walk-forward purgé | +0,2042 | +0,1503 | +0,1229 |
> | réentraînement glissant | +0,1472 | +0,1747 | +0,1196 |
>
> Le correctif baisse un mode et monte l'autre — la contradiction entre modes
> est elle-même le diagnostic. Surtout, en tirant **au hasard** autant de
> trades que le filtre en conserve, on fait aussi bien ou mieux 31,7 % du
> temps (walk-forward) et 15,5 % (glissant) : le méta-labeleur n'apporte rien
> de démontrable, ni avant ni après. Correction reportée dans `RESULTATS.md`.
> Les résultats au niveau *stratégie* ne sont pas touchés — ils n'utilisent
> aucune feature.

### b. Le marché fermé se faisait passer pour du pouvoir prédictif

Les exports Dukascopy contiennent **19,4 %** de bougies plates (`high == low`,
aucun tick) et **10,4 %** de variations à 8 h *exactement* nulles ; le fichier
MT5, 0,02 %. Avec `label = (fwd > 0)`, une variation nulle compte comme une
baisse. Le modèle apprenait donc à **reconnaître le marché fermé**, où « pas de
hausse » est vrai par construction.

Effet mesuré : BSS de **+0,079** sur 2013-2020, contre −0,010 sur 2022-2026.
Une lecture naïve aurait conclu « le modèle marche mieux sur les données
anciennes ». Après correction (variation nulle → indéfinie, masque de barres
vivantes strictement causal) : **−0,008**. Toute la compétence apparente venait
de là.

### c. Collision de noms entre paramètre et métrique

Dans `research_entries.py`, `summarize()` renvoie une clé `n` (nombre de
trades) qui écrasait le paramètre d'entrée `n` de `donchian` (longueur du
canal). Les configurations « figées puis mesurées hors échantillon »
n'étaient **pas** celles choisies sur le train — avec des chiffres
parfaitement plausibles (`donchian(n=1009)`). Corrigé par un préfixe `p_`, et
couvert par un test de non-régression qui relit une ligne de grille et vérifie
qu'elle redonne les mêmes trades.

## 8. Le juge a été vérifié

Avant de conclure quoi que ce soit, les tests statistiques ont été calibrés
empiriquement sur du bruit pur (300 répétitions, on garde la meilleure de 200
configurations sans aucun avantage réel) :

| test | faux positifs |
|---|---|
| t-test brut | **100,0 %** |
| Šidák | 7,0 % |
| Deflated Sharpe Ratio | 0,7 % |

Le t-test brut valide donc *systématiquement* le bruit après un balayage —
c'est la raison d'être de la règle 4 de `CLAUDE.md`. Šidák est correctement
calibré quand les essais sont indépendants ; le DSR reste valide quand ils sont
corrélés, ce qui est le cas d'une grille dense, et il tient compte en prime de
l'asymétrie et de l'épaisseur des queues.

## 9. La piste H1/H4, testée

`SCALPING.md` §4 prédisait que monter d'échelle divise le rapport coût/risque,
l'ATR croissant en √T. **La prédiction est exacte**, et c'est vérifié par test
(`tests/test_resample.py::test_atr_croit_avec_l_echelle`) :

| échelle | coût/risque médian, `donchian` | ratio vs M15 |
|---|---|---|
| M15 | 0,037 | 1,0 |
| H1 | 0,010 | 0,27 |
| H4 | 0,010 | 0,27 |

### Le test décisif : 13,6 ans réunis, spread uniforme

Pris isolément, chaque fichier donne 50 à 300 trades en H4 — très en dessous
des ~200 exigés par la règle 6. Les trois jeux sont donc concaténés
(2013-01 → 2026-07, sans trou ni chevauchement, 23 567 barres H4) avec un
**spread uniforme de 25 points**, ce qui élimine par construction le
confondant du §5. Entraînement 2013-2020 (8 ans), test 2021-2026 (5,5 ans).

| famille | H1 train | H1 TEST | H4 train | H4 TEST |
|---|---|---|---|---|
| **`donchian`** | +0,032 | **+0,028** | +0,075 | **+0,122** |
| `fib` | −0,078 | −0,032 | −0,031 | −0,102 |
| `ma_pullback` | −0,085 | −0,036 | +0,004 | −0,043 |
| `meanrev` | −0,160 | −0,074 | — | −0,017 |

`donchian` est la **seule famille positive**, et elle l'est sur les quatre
cases. C'est cohérent avec le mécanisme : le suivi de tendance est ce qui
supporte le mieux un coût/risque abaissé.

### Pourquoi ce n'est quand même pas un avantage

L'analyse année par année de la configuration H4 retenue est sans appel :

| | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|---|---|---|
| exp_R | +0,12 | −0,20 | −0,16 | +0,25 | +0,14 | −0,06 | +0,23 | +0,31 |

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| exp_R | +0,20 | −0,14 | −0,10 | −0,01 | **+0,47** | **+0,64** |

- **8 années positives sur 14** — à peine mieux qu'une pièce.
- **Trois années négatives consécutives** (2022, 2023, 2024) *dans la période
  de test*.
- Le résultat du TEST tient à **2025 et 2026**. En retirant la seule année
  2025, l'espérance globale tombe de +0,088 à +0,063 et t de 1,53 à 1,19.
- DSR = 0,000. Le Sharpe attendu par pur hasard après ce balayage vaut 0,41
  en H4, contre 0,087 réellement obtenu.

`donchian` est un suiveur de tendance, et 2025-2026 est une tendance haussière
massive sur l'or. **C'est exactement la conclusion de `RESULTATS.md`, un étage
plus haut** : la stratégie capte la tendance, pas une inefficience. Un système
qui perd trois ans d'affilée puis se refait sur un marché exceptionnel n'est
pas un avantage, c'est une exposition longue déguisée.

### Ce que la piste H1/H4 a quand même apporté

Le mécanisme est confirmé et quantifié : monter d'échelle divise bien le
coût/risque par ~3,7, et c'est la seule intervention testée qui fasse passer
une famille du négatif au positif. Mais l'effet est trop petit pour être
distingué du bruit avec l'historique disponible — et **H4 épuise les données**
(23 567 barres, 13,6 ans, c'est tout ce qui existe). Descendre plus bas en
fréquence de trading demanderait plus d'années, pas plus de réglages.

## 10. Ce que ce document ne dit pas

**Aucun avantage exploitable n'a été trouvé, et ce travail n'en crée pas.**

Ce qu'il apporte réellement : la question « est-ce Fibonacci ou est-ce l'or ? »
est désormais tranchée. Quatre familles structurellement différentes échouent
de la même manière et pour la même raison — le rapport coût/risque. Ce n'est
pas un défaut de stratégie, c'est une propriété de l'actif à ce niveau de
coûts et à cette échelle de temps.

~~1. Changer d'échelle de temps vers le haut (H1, H4).~~ **Testé au §9.** Le
mécanisme est confirmé — le coût/risque est bien divisé par ~3,7 — et
`donchian` devient la seule famille positive. Mais l'avantage n'est pas
distinguable du bruit et repose sur 2025-2026, après trois années négatives
consécutives. H4 épuise l'historique disponible.

Pistes qui restent ouvertes, par ordre de plausibilité décroissante :

1. **Plus d'années**, pas plus de réglages. C'est la contrainte qui bloque
   maintenant : en H4 il n'existe que 23 567 barres. Un historique remontant
   aux années 2000 rendrait le test de §9 concluant dans un sens ou dans
   l'autre.
2. **Changer d'actif** pour un instrument à spread relatif plus faible — le
   coût/risque est le seul levier qui ait montré un effet mesurable.
3. **Filtre calendrier macro** (NFP, CPI, FOMC), toujours non fait.

Ce qu'il ne faut **pas** faire, en plus de ne pas ajouter de paramètres :
ré-optimiser `donchian` en H4 sur ce même historique. Le §9 a déjà consommé
la puissance statistique de ce jeu de données ; une configuration qui y
paraîtrait meilleure serait du sur-apprentissage par construction.
