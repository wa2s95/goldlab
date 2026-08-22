# Confirmation RSI/MACD et filtre calendrier macro

Réponse à la demande du 2026-08-17 : « le bot ne trade pas, même en le
laissant toute une journée » et « faire niveaux de retracement + confirmation
RSI/MACD, en gardant un œil sur le calendrier macro (FOMC, NFP, CPI) pour
éviter les faux signaux ».

**Résumé en quatre lignes.** Le silence du bot n'avait rien à voir avec la
stratégie : depuis le 14 août, `generate_signals` ne pouvait structurellement
plus produire de signal sur la dernière barre close, la seule que le live
regarde. Un caractère. La confirmation RSI/MACD, elle, a été implémentée et
mesurée : elle gagne sur le train, perd sur le TEST, et divise le nombre de
trades par 2,5. Le filtre macro n'a **aucun effet mesurable sur l'espérance**
— 36 trades en 13,6 ans tombent dans une fenêtre d'annonce — mais il reste
activé par défaut comme règle d'exécution.

---

## 1. Pourquoi le bot ne tradait pas

Rien à voir avec le marché, le broker ou le calibrage.

`strategy.generate_signals` cherchait une bougie de confirmation dans

```python
end = min(start + max_wait, len(df) - 1)
for i in range(start, end):        # -> i <= len(df) - 2
```

L'indice `len(df) - 1`, c'est-à-dire **la dernière barre close**, n'était
jamais atteint. Tant que le live retenait tout signal non encore journalisé,
le défaut restait invisible : le signal apparaissait simplement une barre plus
tard. Mais depuis le commit 734bcea (14 août), `live.run_iteration` ne retient
que les signaux datés de la barre qui vient de se clore :

```python
last_closed = df.index[-1]
new = ev[(ev.index == last_closed) & (~ev.index.isin(seen))]
```

> Ces deux lignes ont depuis évolué (audit du 2026-08-22) : borner à
> `df.index[-1]` évitait bien la rafale historique au démarrage, mais rendait
> toute barre *non vue* définitivement *perdue* — le tick MT5 peut avoir
> quelques secondes de retard à la clôture, et au réveil suivant `df.index[-1]`
> est déjà la barre d'après. `run_iteration` rattrape désormais les barres
> closes depuis la dernière itération. Le raisonnement de cette section reste
> valable tel quel.

Les deux règles sont individuellement défendables. Ensemble, elles décrivent
un ensemble vide : le bot ne pouvait plus produire un seul signal, quel que
soit le marché, quelle que soit la durée d'exécution. Il n'imprimait plus que
des battements de cœur — ajoutés dans le même commit, ce qui a rendu la panne
parfaitement silencieuse.

Vérification directe, sur les 10 derniers signaux du fichier MT5, en rejouant
la stratégie avec un historique arrêté exactement à la barre du signal :

| | signaux reproduits en temps réel |
|---|---|
| avant correctif | **0 / 10** |
| après correctif | **10 / 10** |

Le correctif tient en un terme (`len(df)` au lieu de `len(df) - 1`), mais il
ouvre un cas que le backtest n'avait jamais eu à traiter : une entrée posée
sur la dernière barre de l'historique n'a aucune barre suivante, donc aucune
résolution possible. `labeling.drop_unresolvable` l'écarte désormais **au
moment de la résolution**, dans les deux résolveurs (référence et vectorisé) :
la dernière barre est une barre de *décision* valide — c'est ce dont le live a
besoin — mais on refuse de statuer sur un trade dont l'avenir n'est pas
encore écrit. Les chiffres de `SCALPING.md` sont donc inchangés.

Deux tests neufs, appliqués à **toutes** les stratégies du registre :

- `test_signal_disponible_des_la_cloture_de_sa_barre` — le symétrique du test
  anti-fuite. Celui-ci vérifie qu'on ne voit pas trop loin ; le nouveau
  vérifie qu'on voit assez loin. Il échoue sur `fib` avec l'ancien code.
- `test_entree_sur_la_derniere_barre_non_resolue`.

## 2. Confirmation RSI / MACD

Ajoutée dans `features.momentum_confirmation`, branchée sur la bougie de
confirmation de la stratégie Fibonacci. Deux sémantiques, mesurées séparément
parce qu'elles répondent à deux questions différentes :

- **attente** (`confirm_wait=True`) : si l'élan manque, on continue d'attendre
  dans la zone. C'est un *décalage* d'entrée.
- **abandon** (`--confirm-strict`) : le setup est jeté. C'est un vrai *filtre*.

Protocole : règle 4 de `CLAUDE.md`. 23 configurations d'entrée balayées et
classées **sur le train seul** (2022-04 → 2024-10), sorties figées à celles de
`SCALPING.md` §5 (k=3, fib_hi=0,786, rr=3, fib_cap 3 ATR, time-stop 32 barres).

Extrait du classement TRAIN (configurations à plus de 200 trades) :

| confirmation | mode | n | exp_R | t |
|---|---|---|---|---|
| RSI<55 + MACD slope | abandon | 568 | **+0,0684** | 1,14 |
| RSI<55 | abandon | 1257 | +0,0596 | 1,45 |
| RSI<55 | attente | 1328 | +0,0565 | 1,42 |
| **aucune (référence)** | — | 1392 | +0,0518 | 1,34 |
| MACD slope | attente | 1178 | +0,0055 | 0,13 |
| MACD cross | attente | 501 | −0,0263 | −0,44 |
| RSI<45 + MACD slope | attente | 728 | −0,0420 | −0,83 |

La meilleure configuration du train est ensuite **figée** et mesurée ailleurs :

| configuration | train (choix) | **TEST** | 2013-2020 | 2021 |
|---|---|---|---|---|
| A. référence | +0,0518 (n=1392) | **+0,0868** (n=987) | −0,1385 | −0,1385 |
| B. référence + filtre macro | +0,0541 | **+0,0864** (n=980) | −0,1396 | −0,1331 |
| C. RSI<55 + MACD slope, abandon | +0,0684 (n=568) | **+0,0623** (n=380) | −0,1361 | −0,1300 |
| D. C + filtre macro | +0,0722 (n=564) | **+0,0602** (n=377) | −0,1368 | −0,1268 |

**Verdict, règle 5 de `CLAUDE.md` : la confirmation n'apporte rien de
démontrable.** Le +0,017 R de gain sur le train est du bruit (t = 1,14, la
référence fait t = 1,34 avec 2,5 fois plus de trades), et il s'inverse sur le
TEST, jamais consulté pendant le choix : **+0,062 contre +0,087 pour la
référence**. Hors régime, les quatre configurations restent franchement
négatives. Le Deflated Sharpe de la configuration D sur le TEST vaut
**0,41** — il faudrait 0,95.

Ce n'est pas un problème de réglage à affiner. Le mécanisme est visible dans
le tableau : la bougie de confirmation est déjà une bougie haussière, donc le
RSI monte presque toujours en même temps ; exiger « RSI qui se retourne »
n'écarte que 1 % des setups. Tout le pouvoir discriminant est dans le **seuil**
(RSI<55 garde 90 % des trades, RSI<45 en garde la moitié et fait pire), et le
MACD en mode abandon divise le nombre de trades par deux sans améliorer
l'espérance hors échantillon.

Les options existent (`--confirm rsi|macd|both`, `--confirm-strict`,
`--rsi-band`, `--macd-mode`) et le défaut reste `none`. Il faut noter que la
confirmation va dans le **sens inverse** de la demande initiale : elle fait
trader *moins* — 568 trades au lieu de 1392 sur les 2,5 ans du train, soit
0,9 par jour de bourse au lieu de 2,2.

## 3. Filtre calendrier macro

`goldlab/macro.py`. Fenêtre d'exclusion autour des annonces, par défaut
−30/+30 minutes ; `before` n'est pas symétrique par hasard : entrer 20 minutes
*avant* le chiffre est au moins aussi dangereux qu'entrer après, la position
étant encore ouverte au moment de la publication.

### Le vrai piège de ce module : le fuseau horaire

Les index de bougies du projet sont **naïfs et hétérogènes** — l'export MT5 et
le flux live sont en heure serveur du broker (EET/EEST), l'export Dukascopy est
en UTC. Les annonces, elles, sont calées sur New York et suivent le DST
américain, qui ne bascule pas les mêmes jours que l'européen. Coder « NFP =
15h30 » en dur serait faux plusieurs semaines par an, dans les deux jeux de
données et dans des sens opposés.

Le module passe donc par `zoneinfo`, et l'hypothèse est **vérifiable sur les
données** — `python -m goldlab.macro --verify` compare l'amplitude de la bougie
d'annonce à l'amplitude médiane :

| jeu | fuseau déclaré | NFP | FOMC |
|---|---|---|---|
| MT5 2022-2026 | Europe/Athens | ×4,76 | ×4,98 |
| Dukascopy 2013-2020 | UTC | ×7,52 | — |
| Dukascopy 2013-2020 | *Europe/Athens* (contrôle négatif) | ×1,65 | — |

Le contrôle négatif est le point important : un fuseau faux donne un ratio de
1,65 au lieu de 7,52. Le test existe justement parce qu'un filtre décalé d'une
heure *a l'air* de fonctionner — il bloque bien 0,4 % des barres, simplement
pas les bonnes.

### Périmètre des dates

- **NFP** : généré par règle (premier vendredi du mois, 8h30 New York). Exact
  sur les 13,6 ans.
- **FOMC** : `data/macro_events.csv`, dates 2021-2026 relevées sur les
  calendriers officiels de la Réserve fédérale.
- **CPI** : **absent, volontairement.** Les dates de publication ne suivent
  aucune règle exploitable (entre le 10 et le 15 selon les mois) et bls.gov
  refuse la récupération automatique. Les inventer ferait bloquer des bougies
  calmes en laissant passer les vraies annonces — le contraire du but.
  Pour les ajouter : coller le calendrier officiel du BLS en lignes
  `AAAA-MM-JJ,cpi` dans `data/macro_events.csv`, puis lancer `--verify` : le
  ratio d'amplitude doit sauter bien au-dessus de 1.

### Effet mesuré : nul sur l'espérance

Espérance des trades dont l'**instant de décision** tombe dans une fenêtre
d'annonce, tous segments confondus, sans aucune sélection :

| segment | n en fenêtre | exp_R en fenêtre | n hors | exp_R hors |
|---|---|---|---|---|
| MT5 2022-2026 | 13 | −0,5143 | 2364 | +0,0688 |
| 2013-2020 | 18 | +0,2692 | 5187 | −0,1400 |
| 2021 | 5 | −1,0254 | 819 | −0,1331 |
| **total** | **36** | **−0,1935** | 8370 | −0,0803 |

> **Chiffres révisés (audit du 2026-08-22).** Ce tableau donnait 49 entrées et
> p = 0,93 jusqu'ici. `filter_events` testait `t_entry`, c'est-à-dire
> l'**ouverture** de la bougie, alors que la stratégie décide et entre à sa
> **clôture** — et alors que le live, lui, interrogeait bien l'instant réel de
> l'ordre (`is_blocked(server_now)`). Une barre entière d'écart entre les deux.
> Corrigé dans `goldlab/macro.py`, verrouillé par
> `tests/test_macro.py::test_le_filtre_teste_la_cloture_et_non_l_ouverture`.
> **La conclusion ne change pas** : elle est renforcée, il y a encore moins de
> trades concernés. Les −0,51 R du segment MT5 portent sur **13 trades** : ce
> n'est pas un résultat, c'est du bruit, et il ne faut pas le lire autrement.

**p = 0,59.** Il n'y a rien à mesurer, et la raison est simple : en 13,6 ans,
la stratégie n'a produit que 36 entrées dans une fenêtre d'annonce. Le ZigZag
demande une impulsion puis un retracement puis une bougie de confirmation —
cette séquence tombe rarement pile sur 8h30 New York. **Le bot évitait déjà
ces fenêtres, sans le savoir.**

L'attente exprimée dans `CLAUDE.md` (« il faudrait qu'elle déplace l'espérance
de ~0,14 R pour changer un signe ») n'est donc pas seulement déçue : la
question est close par le nombre de trades concernés, pas par leur résultat.

### Pourquoi il est quand même actif par défaut

Parce que ce n'est pas une règle d'espérance, c'est une règle d'exécution, et
qu'elle coûte 0,4 % des trades :

- la bougie d'annonce fait **5 fois l'amplitude médiane** : le SL calculé sur
  l'ATR d'avant n'y décrit plus le risque réel ;
- le backtest facture 8 points de slippage forfaitaires, hypothèse qui n'a
  aucun sens sur un NFP — le live y paierait bien davantage, et cet écart-là
  n'apparaît dans aucune des colonnes ci-dessus ;
- en live, le signal reste **journalisé** et seul l'ordre est refusé, avec le
  motif en clair (`fenetre macro nfp (-30/+30 min)`). `compare_live_backtest.py`
  continue donc de voir la même liste de signaux que le backtest.

Se désactive par `--no-macro-filter`.

## 4. Compteur de configurations

23 configurations d'entrée + 2 variantes de filtre macro = **25**.
Compteur cumulé : 2635 → **2660**. Reporté dans `CLAUDE.md`.

## 5. Reproduire

```bash
python -m pytest tests/ -q
```

```bash
python -m goldlab.macro --verify
```

```bash
python research_confirmation.py
```

## 6. Ce que ce document ne dit pas

Il ne dit pas que le bot est devenu rentable. La conclusion de `RESULTATS.md`
et de `SCALPING.md` §6 est inchangée : **aucun avantage exploitable n'est
démontré sur cet actif à ce niveau de coûts**, les trois régimes hors
échantillon restent négatifs, et ni la confirmation d'élan ni le filtre macro
n'y changent quoi que ce soit. Deux idées de recherche de plus ont été testées
et rendent un résultat négatif ; c'est leur seule contribution, et elle est
comptée dans le compteur d'essais.

Ce qui a réellement changé, c'est qu'un bot qui n'exécutait rien exécute à
nouveau.
