# Résultats — stratégie Fibonacci sur XAUUSD

**Conclusion : hypothèse rejetée.** Une stratégie de retracement Fibonacci sur
l'or présente une espérance positive sur 2022–2026 (+0,207 R par trade après
filtrage par meta-labeling, Sharpe 1,92) mais négative sur les deux autres
régimes testés. L'avantage apparent s'explique par le marché haussier
exceptionnel de la période, pas par une inefficience exploitable.

12,3 années de données, 330 000 barres M15, trois régimes de marché.

---

## 1. Question de départ

La stratégie testée est classique en trading discrétionnaire :

> tendance → impulsion → retracement en zone Fib 50–61,8 % → bougie de
> confirmation → entrée, stop sous le 78,6 %, take-profit à *n* × R

Question : cette structure a-t-elle une espérance positive après coûts, et
une couche d'apprentissage automatique peut-elle l'améliorer ?

## 2. Protocole

Ce qui distingue ce travail d'un backtest ordinaire :

- **Détection de swing causale.** Le ZigZag ATR ne déclare un pivot qu'après
  retournement confirmé ; l'indice de confirmation est toujours postérieur à
  celui du pivot.
- **Triple barrière avec coûts réels.** Spread barre par barre quand le fichier
  le fournit, slippage, hypothèse pessimiste quand SL et TP tombent dans la
  même bougie (on compte une perte).
- **Meta-labeling** plutôt que prédiction de direction : le modèle ne prédit
  pas où va l'or, il prédit si un signal déjà généré mérite d'être pris.
- **Walk-forward purgé avec embargo.** Les trades encore ouverts au début d'un
  segment de test sont retirés de l'entraînement.
- **Délai de résolution respecté.** Un trade peut mettre 48 h à se clôturer ;
  tant qu'il n'est pas résolu, son étiquette n'existe pas et le modèle ne peut
  pas apprendre de lui. Une file d'attente explicite le garantit.
- **Six tests anti-fuite** dont le plus important : `build_features(df[:t])`
  doit être identique à `build_features(df)[:t]`. Si tronquer l'historique
  change le passé, une feature regarde le futur.

## 3. Premier résultat — 2022–2026 (positif)

100 372 barres, 4,3 ans. L'or passe de 1 950 à 4 048 $ (+108 %).

| | valeur |
|---|---|
| signaux | 2 377 |
| espérance brute | +0,091 R |
| CAGR (risque 0,5 %/trade) | +26,7 % |
| drawdown max | −19,3 % |
| Sharpe | 1,27 |

Avec le filtre de meta-labeling en walk-forward purgé : **+0,207 R**,
Sharpe 1,92, drawdown ramené à −9,3 %.

> ### ⚠️ Correction du 2026-08-10 — ce +0,207 R est caduc
>
> Ce chiffre a été produit avec `htf_vol` NaN **70,9 %** du temps et
> `htf_slope` NaN 23,3 % : `resample("4h")` fabriquait des bougies de week-end
> vides et `rolling(20)` propageait leurs NaN. Comme `model.py` applique
> `np.nan_to_num(nan=0.0)`, le méta-labeleur lisait « volatilité nulle » là où
> la valeur était simplement absente. Défaut corrigé dans `features.py`
> (voir `RESULTATS_STRATEGIES.md` §7a).
>
> **Recalcul à features réparées** — mêmes signaux, mêmes labels, mêmes poids,
> même protocole ; seule change la construction des features :
>
> | mode | avant (cassé) | après (corrigé) | référence sans filtre |
> |---|---|---|---|
> | walk-forward purgé | +0,2042 | **+0,1503** | +0,1229 |
> | réentraînement glissant | +0,1472 | **+0,1747** | +0,1196 |
>
> Le correctif *baisse* un mode et *monte* l'autre — c'est en soi le
> diagnostic annoncé par le README : quand les modes d'apprentissage se
> contredisent, le signal est trop faible pour être stable.
>
> **Le gain n'est pas distinguable du hasard.** En tirant AU HASARD autant de
> trades que le filtre en conserve, on fait aussi bien ou mieux **31,7 %** du
> temps (walk-forward) et **15,5 %** du temps (glissant). C'est la seule
> comparaison honnête : garder moins de trades modifie déjà l'espérance
> mécaniquement, indépendamment de toute compétence.
>
> Le méta-labeling n'apportait donc rien de démontrable, avant comme après.
> La conclusion générale du document — hypothèse rejetée — en sort
> **renforcée**, pas affaiblie.

Un test de contrôle à entrées aléatoires (même sens, même risque, même RR)
donne +0,011 R contre +0,091 R pour Fibonacci, soit un écart de z = 2,47. La
logique Fibonacci apportait donc bien quelque chose — sur cette période.

## 4. La suspicion

Trois raisons de ne pas s'arrêter là :

1. **18 configurations avaient été testées.** Le meilleur t-stat était de 2,55.
   Après correction de Šidák pour 21 essais cumulés, p ≈ 0,11 — non
   significatif. Un t de 2,5 sur vingt tirages est banal.
2. **Le RR élevé est structurellement avantagé** dans un marché à tendances
   longues. Laisser courir les gagnants marche mécaniquement quand le sous-jacent
   double.
3. **Volatilité et direction sont confondues** sur cette période : le ratio
   volatilité/coût élevé et le marché haussier arrivent en même temps.

## 5. Test hors régime — 2013–2020 (échec)

229 140 barres, 8 ans, obtenues chez un autre fournisseur. L'or chute de
1 674 à 1 047 $, stagne en range jusqu'en 2018, puis remonte à 1 895 $. Le
régime inverse du précédent. Configuration figée à l'avance, aucune
réoptimisation.

| | espérance | t-stat | années positives |
|---|---|---|---|
| k=2, RR=2 | −0,190 R | −13,9 | 0 / 8 |
| k=3, RR=3 | −0,115 R | −5,2 | 0 / 8 |

Deux effets se cumulent. **Le signal brut était six fois plus faible** : à coût
nul, +0,021 R contre +0,130 R. Et **les coûts mordent 2,5 fois plus fort**, le
risque médian par trade tombant de 6,15 $ à 2,45 $ — l'or valait 1 200 $ avec
13,8 % de volatilité au lieu de 2 700 $ avec 18,9 %.

Le seuil de rentabilité en spread : environ 4 points sur 2013–2020, plus de 50
sur 2022–2026.

## 6. Le désalignement d'objectif

C'est le résultat le plus instructif du projet.

Sur 2013–2020, le filtre de meta-labeling ne se contentait pas d'être inutile :
il **dégradait** la performance, et les trois régimes d'apprentissage
tombaient tous sous la référence. Trois méthodes indépendantes du mauvais côté,
ce n'est pas du hasard.

En classant les trades par ratio risque/coût :

| quintile | taux de TP | espérance nette |
|---|---|---|
| Q1 (petit risque) | **26,2 %** | −0,217 R |
| Q3 | 23,8 % | −0,125 R |
| Q5 (gros risque) | **18,5 %** | −0,017 R |

Les deux colonnes vont dans des directions **opposées**. Corrélation du taux de
TP avec le ratio : −0,063. Du R net : +0,042.

Le modèle était entraîné sur `label = 1 si TP touché avant SL`. Il apprenait
donc à maximiser le **taux de réussite**. Or les trades à petit risque en
dollars ont le meilleur taux de réussite et la pire espérance nette, parce que
le spread y représente une fraction bien plus grande du R. Le modèle
sélectionnait exactement les trades à éviter — en faisant précisément ce qu'on
lui avait demandé.

**Correctif** : `label = int(pnl / risk > 0)`, c'est-à-dire le R net après
coûts. Sur 2022–2026, l'espérance filtrée passe de +0,141 à **+0,207 R** et le
t-stat de 1,69 à 2,54. Sur 2013–2020, l'amélioration est réelle mais
insuffisante : le filtre reste sous la référence. Un meilleur objectif ne crée
pas un avantage là où il n'y en a pas.

## 7. Test décisif — 2021 (rejet)

37 323 barres, 16 mois jamais utilisés : ni pour choisir k=3/RR=3, ni pour
concevoir le correctif de label, ni pour calibrer un seuil. Régime de range
(1 680–1 950 $) à volatilité intermédiaire.

Si l'avantage dépendait du ratio volatilité/coût, l'espérance aurait dû être
proche de zéro. Elle est de **−0,114 R sur 824 signaux** (t ≈ −2,2), au même
niveau que 2013–2020. Le seuil d'interprétabilité avait été fixé à −0,05 avant
lecture du résultat.

Les trois modes de meta-labeling restent négatifs : −0,080, −0,161, −0,320 R.

## 8. Conclusion

| période | régime | espérance | IC 95 % |
|---|---|---|---|
| 2013–2020 | krach puis range | −0,101 R | [−0,145 ; −0,058] |
| 2021–avr. 2022 | range | −0,114 R | [−0,223 ; −0,004] |
| 2022–2026 | marché haussier | +0,098 R | [+0,027 ; +0,167] |

Une seule période positive sur trois, et c'est le marché haussier. La stratégie
captait la tendance, pas une inefficience. **Rejetée.**

### Résultat annexe : l'apprentissage continu déçoit

Le mode incrémental (SGD `partial_fit`, mise à jour trade par trade) est le
**pire des trois sur les trois jeux de données**, sans exception : −0,320 R sur
2021, −0,204 sur 2013–2020, +0,150 contre +0,207 sur 2022–2026. Trois périodes
indépendantes, même classement.

L'apprentissage continu sur-réagit au bruit récent et oublie. Le
réentraînement périodique sur fenêtre glissante fait mieux, le walk-forward
classique fait mieux encore. Contre-intuitif, et robuste.

## 9. Limites

- Les données 2013–2020 et 2021 n'ont pas de colonne spread ; une hypothèse
  fixe (15–20 points) a été utilisée. La sensibilité à ce paramètre est
  documentée et ne change pas la conclusion.
- Les données proviennent de deux fournisseurs différents, en fuseaux
  différents. Les jeux sont donc traités séparément, jamais fusionnés.
- Aucun filtre calendrier macro (NFP, CPI, FOMC) n'a été appliqué.
- L'ordre intra-barre est inconnu sans données tick ; l'hypothèse retenue est
  systématiquement défavorable.

## 10. Reproduire

```bash
pip install pandas numpy scipy scikit-learn lightgbm pytest
python -m pytest tests/ -q          # 6 tests anti-fuite

python run_analysis.py --csv data/XAUUSD_M15_2022-2026.csv \
    --k 3 --rr 3 --fib-hi 0.786 --n-trials 21
python run_analysis.py --csv data/xauusd-m15-bid-2013-01-01-2020-12-31.csv \
    --k 3 --rr 3 --fib-hi 0.786 --spread 20 --n-trials 21
python run_analysis.py --csv data/xauusd-m15-bid-2021-01-01-2022-04-19.csv \
    --k 3 --rr 3 --fib-hi 0.786 --spread 15 --n-trials 21
```

Données 2013–2022 reproductibles à l'identique :

```bash
npx dukascopy-node -i xauusd -from 2013-01-01 -to 2020-12-31 -t m15 -f csv
npx dukascopy-node -i xauusd -from 2021-01-01 -to 2022-04-19 -t m15 -f csv
```
