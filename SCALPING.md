# Recalibrage SL/TP — passage en régime court

Réponse à la demande : « le SL et le TP sont trop larges, les trades ne
bouclent jamais, passer le bot en scalping ».

**Résumé en trois lignes.** Le diagnostic est en partie exact, mais la cause
n'est pas celle supposée : le trade *médian* durait déjà 2 à 4 h, c'est la
**queue** de distribution qui ne bouclait pas — et en production elle ne
bouclait *jamais*, parce que `live.py` n'avait aucune barrière temporelle
alors que le backtest en a une. Resserrer les distances, testé sur 960
configurations, **dégrade l'espérance de façon monotone** : c'est le ratio
coût/risque qui décide, et il explose quand le stop se resserre.

---

## 1. Ce que le bot faisait réellement

Journal live du 8 mai au 27 juillet 2026, 192 signaux :

| issue | n |
|---|---|
| `skipped` — une position déjà ouverte | 106 |
| `rejected` — retcode 10016 *Invalid stops* | 85 |
| `filled` | **1** |

Un seul ordre passé en deux mois et demi. Ce trade unique
(11 juin, short, entrée 4102,04, SL 4154,16, TP 3997,79) avait un risque de
**52,12 $** — le 99ᵉ centile de la distribution — et était **toujours ouvert
47 jours plus tard**. C'est lui qui a fait sauter les 106 signaux suivants via
`max_positions=1`.

Donc : « le trade ne boucle jamais » était littéralement vrai, pour un trade,
pour une raison d'exécution — pas de calibrage.

## 2. Les distances étaient-elles hors d'échelle ?

Volatilité de référence, XAUUSD M15, 100 372 barres (avr. 2022 → juil. 2026) :
ATR(14) médian **2,90 $**, range médian d'une bougie 2,69 $, spread médian
**6 points** (0,06 $), 12 points en 2024, 20 points au 95ᵉ centile.

Distances produites par le stop Fibonacci 78,6 % (k=3, rr=3) :

| | médiane | p90 | p99 | max |
|---|---|---|---|---|
| risque / ATR | 1,94 | 3,49 | 5,46 | 10,26 |
| risque en $ | 6,15 | 21,37 | 52,27 | 207,18 |

La médiane est saine — moins de 2 ATR. C'est la queue qui pose problème, et
elle le fait exactement là où on l'attend :

| quintile de risque | risque médian | détention médiane | détention p90 | timeout |
|---|---|---|---|---|
| Q1 | 0,89 ATR | 4 barres (1 h) | 23 barres | 0,0 % |
| Q3 | 1,94 ATR | 17 barres (4 h) | 83 barres | 1,7 % |
| **Q5** | **3,49 ATR** | **45 barres (11 h)** | **192 barres (48 h)** | **12,6 %** |

Le stop Fibonacci est proportionnel à la **longueur de la jambe** d'impulsion,
pas à la volatilité courante. Quand le ZigZag détecte une impulsion très
longue, la distance suit sans limite — d'où le trade à 52 $ de risque.

## 3. Protocole de calibrage

Règle 4 de `CLAUDE.md` : aucun réglage n'est choisi sur l'ensemble des données.

- **Grille balayée et gagnant choisi uniquement sur TRAIN** (2022-04 → 2024-10).
- Configuration ensuite **figée**, mesurée sur **TEST** (2024-11 → 2026-07,
  jamais regardé pendant le choix), puis sur deux régimes entièrement
  différents : **2013-2020** (krach puis range) et **2021** (range).
- 960 configurations : 3 modèles de sortie × k ∈ {2, 3} × fib_hi ∈ {0,618,
  0,786} × rr ∈ {1 ; 1,5 ; 2 ; 3} × time-stop ∈ {4, 8, 16, 32, 96} barres,
  et 6 multiplicateurs ATR ou 5 plafonds ATR selon le modèle.

Trois modèles de sortie, ajoutés dans `strategy.py` via `exit_model` :

| valeur | SL |
|---|---|
| `fib` | 78,6 % de la jambe — comportement historique, inchangé par défaut dans la fonction |
| `atr` | `sl_atr × ATR(14)` |
| `fib_cap` | stop Fibonacci, **rapproché s'il dépasse `sl_cap_atr × ATR`** |

**Les entrées ne changent jamais.** Le ZigZag, la zone Fibonacci 50–61,8 %, la
bougie de confirmation, le sens du trade et le garde-fou de setup dégénéré sont
identiques dans les trois modèles — c'est vérifié par
`tests/test_exits.py::test_le_modele_de_sortie_ne_change_pas_les_entrees`, qui
compare `i_entry`, `side` et `entry` ligne à ligne.

## 4. Résultat : le scalping serré est réfuté

Espérance en R par trade, coûts inclus (spread barre par barre + 8 points de
slippage). Les colonnes 2013-20 et 2021 n'ont servi à aucun choix.

| configuration | détention méd. | dét. p90 | win % | coût/risque | train | **TEST** | 2013-20 | 2021 |
|---|---|---|---|---|---|---|---|---|
| **0.** live actuel (k2, rr2, fib) | 2 h 15 | 12 h | 34,3 | 0,016 | −0,019 | −0,002 | −0,146 | −0,193 |
| **1.** RESULTATS.md (k3, rr3, fib) | 3 h 45 | 21 h 48 | 29,5 | 0,013 | +0,077 | +0,113 | −0,135 | −0,142 |
| **2.** fib_cap 3 ATR, rr3, 8 h ✅ | 3 h 45 | **8 h** | 38,0 | 0,014 | +0,052 | +0,087 | −0,139 | −0,139 |
| 3. fib_cap 1 ATR, rr3, 24 h | 1 h 15 | 5 h 12 | 26,1 | 0,026 | +0,042 | +0,010 | −0,233 | −0,234 |
| 5. fib_cap 1 ATR, rr3, 4 h | 1 h 15 | 4 h | 31,5 | 0,026 | +0,002 | −0,005 | −0,240 | −0,263 |
| 7. ATR 1,5, rr3, 24 h | 2 h 30 | 11 h 12 | 27,8 | 0,017 | +0,081 | +0,076 | −0,149 | −0,088 |
| 8. ATR 0,8, rr2, 4 h | **45 min** | 2 h 30 | 34,1 | 0,032 | −0,054 | −0,040 | −0,292 | −0,324 |

La relation est **monotone et sans exception** : plus le stop est serré, plus
`coût/risque` monte, plus l'espérance descend — sur les quatre segments à la
fois. Le bas de la grille complète le montre sans ambiguïté : `SL = 0,4 ATR,
TP = 1 R` donne **−0,30 R par trade, t = −16** avec un coût/risque de 0,16.

Ce n'est pas un artefact du choix de spread. Sur la configuration 7, en
ajoutant du spread au fichier :

| spread médian | 6 pts | 16 pts | 26 pts | 36 pts | 56 pts |
|---|---|---|---|---|---|
| espérance | +0,078 | +0,055 | +0,032 | **+0,010** | −0,032 |
| coût/risque | 0,033 | 0,056 | 0,078 | 0,098 | 0,138 |

Le seuil de rentabilité est atteint vers **35–40 points de spread**. Le fichier
MT5 utilisé ici est exceptionnellement serré (6 points médians) ; si le broker
démo affiche 20–30 points sur l'or, l'avantage mesuré est déjà largement
consommé avant même de resserrer quoi que ce soit.

### Sur M5 / M1

Non testé faute de données — et volontairement non téléchargé, parce que le
résultat est déterminé par le seul mécanisme ci-dessus. L'ATR décroît
approximativement en √T : ATR(M5) ≈ ATR(M15)/√3 ≈ 0,58 ×. À multiplicateur ATR
égal, le coût/risque en M5 est donc **≈ 1,7 × celui du M15**, et ≈ 3,9 × en M1.
Or la configuration 8, déjà à 0,032 de coût/risque en M15, perd 0,04 R par
trade. Descendre de timeframe déplace le curseur du mauvais côté d'un rapport
que le tableau ci-dessus montre déjà décisif.

## 5. Paramètres retenus

Configuration **2**, seule à satisfaire la contrainte « 90 % des trades résolus
en moins de 8 h » sans effondrer l'espérance :

```
--k 3  --fib-hi 0.786  --rr 3
--exit-model fib_cap  --sl-cap-atr 3.0
--max-hold-bars 32          # 32 barres M15 = 8 h
--max-spread-ratio 0.08
```

Justification paramètre par paramètre :

- **`sl_cap_atr = 3.0`** — coupe au 90ᵉ centile de la distribution `risque/ATR`
  (3,49). Le plafond ne touche donc que le décile qui produisait les détentions
  de 11 h à 48 h, et laisse la géométrie Fibonacci intacte sur 90 % des trades.
  Un plafond plus bas (2,0 puis 1,5) coûte 0,03 puis 0,04 R sur TEST pour un
  gain de durée marginal.
- **`rr = 3`** — le RR bas est éliminé par la grille sur les quatre segments :
  à TP serré, le spread représente une fraction bien plus grande du gain visé.
  Le RR n'est pas un choix de confort ici, c'est ce qui garde `coût/risque` à
  0,014 au lieu de 0,032.
- **`max_hold_bars = 32`** — doit valoir exactement le `max_bars` passé à
  `apply_triple_barrier`. Ramène la détention p90 de 21 h 48 à 8 h et fait
  monter le win rate de 29,5 % à 38,0 %, au prix de 29 % de sorties en timeout
  et de 0,026 R d'espérance sur TEST. C'est le prix de la discipline temporelle,
  et il est explicite.
- **`max_spread_ratio = 0.08`** — l'étude de sensibilité place le point mort
  vers coût/risque ≈ 0,10. Refuser une entrée au-delà de 8 % évite de prendre
  un trade déjà mort à l'ouverture, typiquement pendant les publications macro.
- **`k = 3`, `fib_hi = 0.786`** — ce ne sont pas de nouveaux réglages : ce sont
  ceux de `RESULTATS.md`. La découverte est que **le bot tournait avec k=2 /
  rr=2 / fib_hi=0,618**, la plus mauvaise configuration de la grille sur les
  quatre segments simultanément.

Ces valeurs sont les défauts de `goldlab/live.py`. Le comportement historique
reste accessible : `--exit-model fib --k 2 --rr 2 --fib-hi 0.618
--max-hold-bars 0`.

## 6. Ce que ce document ne dit pas

**Il n'y a pas d'avantage exploitable ici, et ce travail n'en crée pas.**

- Les trois régimes hors échantillon restent négatifs, pour toutes les
  configurations sans exception : −0,139 R sur 2013-2020 et sur 2021 pour la
  configuration retenue. La conclusion de `RESULTATS.md` — hypothèse rejetée,
  la stratégie captait la tendance haussière — est **inchangée**.
- Sur 2022-2026, la configuration retenue donne t = 2,18 (p = 0,015 brut). Avec
  les **2 635 configurations cumulées** désormais essayées (compteur à jour dans `CLAUDE.md` ; 981 au moment de la rédaction), la p-value dégonflée
  de Šidák vaut **1,00**. Statistiquement, il ne reste rien.
- Le Monte-Carlo donne un drawdown médian de −20 % et de −34 % au 95ᵉ centile,
  sur une période où l'or a doublé.

Ce que ce recalibrage apporte réellement, et c'est tout : le bot **cycle** —
détention p90 divisée par 2,7, un time-stop qui existe, des ordres qui ne sont
plus rejetés — et il tourne sur une configuration qui n'est pas la pire de la
grille. Un bot qui exécute correctement une stratégie à espérance nulle reste
une stratégie à espérance nulle, mais au moins on mesure ce qu'on croit
mesurer.

Avec `max_positions = 1`, un taux de 558 trades/an et une détention médiane de
15 barres, le bot est occupé ≈ 35 % du temps : il continuera d'ignorer environ
un tiers des signaux. `--max-positions 2` corrige ce point mais double
l'exposition — à décider séparément, ce n'est pas mesuré ici.

## 6bis. Configuration expérimentale — scalping serré, tenue < 1h

Demandée explicitement le 2026-08-07 après que la config recommandée (§5) se
soit avérée trop peu fréquente (~1,6-2,2 trades/jour) au goût de
l'utilisateur. Balayage ciblé : `sl_cap_atr ∈ {1,0 ; 1,5}`,
`max_hold_bars ∈ {4, 8}` (1 h, 2 h), `rr ∈ {1 ; 1,5 ; 2 ; 3}`, k=3,
fib_hi=0,786 fixés. 16 configurations, choix sur TRAIN uniquement.

**Retenue sur TRAIN :** `sl_cap_atr=1.5`, `rr=3`, `max_hold_bars=4` (1 h) —
+0,0157 R, mais **t = 0,59, non significatif même sur le train**.

| segment | n | exp_R | t | win % | timeout % | coût/risque |
|---|---|---|---|---|---|---|
| train (choix) | 1392 | +0,0157 | 0,59 | 46,3 | 68,0 | 0,050 |
| **TEST** | 987 | **−0,0095** | −0,32 | 48,1 | 67,0 | 0,019 |
| 2013-2020 | 5205 | **−0,1712** | −13,36 | 39,0 | 63,2 | 0,175 |
| 2021 | 824 | **−0,2150** | −6,54 | 36,5 | 57,9 | 0,124 |

**Verdict, sans détour (règle 5 de CLAUDE.md) :** cette configuration est
négative dès le segment TEST, jamais utilisé pour le choix — le +0,0157 R
sur train n'était pas un signal, c'était du bruit (t < 1). Sur les deux
régimes hors échantillon elle est fortement négative, avec un coût/risque
qui monte jusqu'à 17,5 % : à 1 h de détention, la bougie n'a le temps de
faire ni SL ni TP dans 60-68 % des cas, la sortie se fait au prix du
marché après le time-stop — c'est-à-dire à peu près une sortie aléatoire,
payée du plein prix du spread.

**Ce n'est pas une hypothèse à sauver avec un nouveau paramètre.** Elle est
mise à disposition ci-dessous parce que demandée explicitement et en toute
connaissance de cause, pas parce que le backtest la recommande.

```bash
python -m goldlab.live \
  --k 3 --fib-hi 0.786 --rr 3 \
  --exit-model fib_cap --sl-cap-atr 1.5 \
  --max-hold-bars 4 \
  --max-spread-ratio 0.08
```

## 7. Reproduire

```bash
python -m pytest tests/ -q
```

```bash
python research_scalping.py --train-end 2024-10-31 --max-hold 32
```

```bash
python run_analysis.py --csv data/XAUUSD_M15_202204200100_202607240200.csv --k 3 --rr 3 --fib-hi 0.786 --n-trials 2635
```

Paper-trading avec les nouveaux défauts (aucun ordre envoyé) :

```bash
python -m goldlab.live --journal live_signals_scalp.jsonl
```
