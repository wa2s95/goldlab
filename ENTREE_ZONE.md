# Entrée strictement dans la zone Fibonacci — résultat négatif

Réponse à l'audit du 2026-08-22 : « 58 % des entrées sont moins profondes que
la zone 50 % annoncée. Est-ce que corriger ça améliore l'espérance ? »

**Réponse en trois lignes.** Non — et pas de peu : exiger le close dans la zone
**dégrade l'espérance sur les quatre segments à la fois**. La cause est
exactement le mécanisme de `SCALPING.md` §4, mais je l'avais prédit à
l'envers : entrer plus profond réduit le risque en dollars, donc **augmente**
le rapport coût/risque. Et surtout, les entrées « hors zone » ne sont pas de
mauvais trades : leur espérance est indiscernable de celle des autres
(écart +0,005 R, p = 0,94). **Le défaut était dans la docstring, pas dans les
trades.**

Reproduction : `python research_entry_zone.py`.

---

## 1. L'écart constaté

`strategy.py` annonçait « retracement en zone 50-61,8 % → bougie de
confirmation → entrée ». Le code teste le contact de la zone sur la **mèche**
(`low <= z_hi`) mais entre au **close** — et la bougie de confirmation étant
haussière, son close est en haut de la bougie. Une mèche qui pique la zone et
remonte donne donc une entrée bien moins profonde que les 50 % annoncés.

| | n | min | p05 | médiane | p95 | hors zone | risque médian |
|---|---|---|---|---|---|---|---|
| A. référence (mèche) | 2 377 | **0,015** | 0,305 | 0,479 | 0,648 | **58,3 %** | 5,85 $ |
| B. close dans la zone | 1 655 | 0,500 | 0,505 | 0,558 | 0,674 | 0,0 % | 4,51 $ |

Une entrée à 0,015 de profondeur est collée au sommet de l'impulsion : le stop
restant au 78,6 %, elle risque `0,771 × jambe` là où la médiane risque
`0,307 × jambe`. L'écart est réel, il est gros, et il n'était documenté nulle
part.

## 2. Hypothèse testée, formulée avant de regarder le TEST

> Exiger le close dans la zone réduit le risque par trade, donc le rapport
> coût/risque, donc — si le mécanisme de `SCALPING.md` §4 est le bon —
> améliore l'espérance.

**Cette hypothèse est fausse, et elle l'est pour une raison arithmétique**
qu'il aurait fallu voir avant de lancer la mesure : le coût (spread +
slippage) est fixe **en dollars**, pas en fraction du risque. Diviser le risque
par 1,3 multiplie donc le coût/risque par 1,3.

| | risque médian | coût/risque médian |
|---|---|---|
| A. référence | 5,85 $ | 0,0268 |
| B. close dans la zone | 4,51 $ | **0,0349** |

`SCALPING.md` §4 avait établi la relation « plus le stop est serré, plus
coût/risque monte, plus l'espérance descend, sur les quatre segments à la
fois ». Ce test l'atteint par une porte entièrement différente — la géométrie
de l'entrée et non le calibrage du stop — et **la confirme**.

## 3. Protocole

Règle 4 de `CLAUDE.md`. **Une seule configuration nouvelle**, donc aucune
grille à classer : le train sert à regarder, le TEST à trancher, 2013-2020 et
2021 à vérifier que ça survit à un changement de régime.

Les bornes de la zone ne sont **pas** balayées — `fib_lo = 0,50` et
`fib_hi = 0,786` viennent de `SCALPING.md` §5 et la puissance statistique de
cet historique est consommée. Les sorties ne bougent pas d'un cran : k = 3,
rr = 3, stop Fibonacci plafonné à 3 ATR, time-stop 32 barres.

## 4. Résultat : négatif sur les quatre segments

Espérance en R par trade, coûts inclus (spread barre par barre sur MT5,
25 points supposés sur Dukascopy, + 8 points de slippage).

| segment | A. référence | **B. close dans la zone** | écart | coût/risque A → B |
|---|---|---|---|---|
| train 2022-04 → 2024-10 | **+0,0518** (n=1392, t=1,34) | −0,0258 (n=961, t=−0,53) | **−0,078** | 0,037 → 0,047 |
| **TEST** 2024-11 → 2026-07 | **+0,0868** (n=987, t=1,83) | +0,0582 (n=695, t=0,99) | **−0,029** | 0,014 → 0,019 |
| 2013-2020 | **−0,1385** (n=5205) | −0,2138 (n=3230) | **−0,075** | 0,132 → 0,167 |
| 2021 | **−0,1385** (n=824) | −0,1689 (n=511) | **−0,030** | 0,094 → 0,115 |

B est plus mauvais partout, et le coût/risque monte partout. L'écart n'est
individuellement significatif nulle part (Welch p = 0,21 sur le train,
p = 0,71 sur le TEST) — mais **quatre segments dans le même sens, avec un
mécanisme identifié et déjà mesuré ailleurs**, ne se lisent pas comme quatre
tirages indépendants à p = 0,2.

La règle 6 est respectée : 695 trades hors échantillon, largement au-dessus
des ~200 exigés.

## 5. Le point décisif : les entrées « hors zone » ne sont pas mauvaises

C'est le seul endroit de cette étude où la comparaison est appariée — ailleurs,
B décale des entrées et produit des trades que A n'a jamais eus.

| entrées de A | n | profondeur médiane | espérance |
|---|---|---|---|
| que B **écarte** (hors zone) | 1 387 | 0,436 | **+0,0636 R** |
| que B **garde** (dans la zone) | 990 | 0,566 | **+0,0684 R** |

Écart : **+0,005 R, Welch t = 0,08, p = 0,94.**

Autrement dit : les 58 % d'entrées peu profondes rapportent exactement autant
que les autres. Le stop plus large qu'elles impliquent est compensé par un TP
proportionnellement plus lointain — c'est le propre d'une mesure en R. Il n'y
avait rien à récupérer.

## 6. Décomposition de B : ce n'est pas un filtre

Sur les 1 655 entrées de B, **990 gardent leur horodatage et 665 sont décalées**
plus tard dans le même setup (le setup n'est pas abandonné, on continue
d'attendre dans la zone — même sémantique que `confirm_wait=True`). B n'est
donc pas un sous-ensemble de A : c'est une autre stratégie. On ne peut pas
conclure en comparant les deux sur leurs seules entrées communes.

## 7. Sanction statistique

Deflated Sharpe sur le TEST, deux lectures (`backtest.deflated_sharpe`) :

| | SR/trade | DSR local (2 configs) | DSR cumulé (n_trials = 2661) |
|---|---|---|---|
| A. référence | 0,0583 | 0,949 | 0,041 |
| B. close dans la zone | 0,0376 | **0,790** | **0,005** |

Il faut 0,95. B échoue sur les deux lectures. À noter au passage : **la
référence elle-même échoue sur la lecture cumulée** (0,041) et arrive tout
juste sous le seuil en local (0,949). Ce n'est pas une découverte de cette
étude — c'est le constat de `RESULTATS_STRATEGIES.md`, et il est intact.

## 8. Conséquence sur le code

- `--entry-in-zone` **reste disponible et reste désactivé par défaut**. Il n'y
  a désormais plus de raison de l'activer : c'est mesuré.
- **La docstring de `strategy.py` était le vrai défaut**, et elle est corrigée :
  la stratégie n'entre pas « dans la zone 50-61,8 % », elle entre **au close
  d'une bougie haussière dont la mèche a touché la zone**. Ce n'est pas la même
  chose, et c'est ce qui a été mesuré depuis le début.
- Ne pas rouvrir en balayant `fib_lo` / `fib_hi` : c'est là que se trouve tout
  le pouvoir discriminant restant, et sa puissance statistique est consommée.

**Compteur d'essais : 2660 → 2661.**
