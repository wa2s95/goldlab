# Contexte projet

Recherche quantitative sur XAUUSD (or), M15, exécution via MetaTrader 5 en
compte démo. Stratégie de base : retracement Fibonacci. Couche IA :
meta-labeling. Propriétaire : étudiant ingénieur, spé Data & IA.

Objectif réel : déterminer si ce système a une espérance positive après coûts,
et si oui la mettre en production sur démo. **L'objectif n'est pas de produire
un joli backtest.**

# Règles non négociables

1. **Aucune feature ne regarde le futur.** Après toute modification de
   `features.py`, `strategy.py` ou `labeling.py`, lancer `pytest tests/ -q`.
   Si `test_features_ne_dependent_pas_du_futur` casse, corriger avant tout
   autre travail.

2. **Le délai de résolution des trades est sacré.** Un modèle ne peut
   apprendre d'un trade qu'à partir de `t1` (sa clôture), jamais à partir de
   `t_entry`. Toute nouvelle boucle d'apprentissage doit respecter ça.

3. **Les coûts sont toujours inclus** : spread variable de l'or, slippage,
   commission. En cas de doute, prendre l'hypothèse pessimiste. Si SL et TP
   sont touchés dans la même bougie → perte.

4. **Pas d'optimisation de paramètres sur l'ensemble des données.** Tout
   réglage se choisit sur un segment d'entraînement et se mesure ailleurs.
   Tenir à jour le compteur de configurations testées et le passer en
   `n_trials` à `deflated_pvalue`. Concrètement : `run_analysis.py` expose
   `--n-trials` (défaut 1) ; il faut y mettre le nombre **cumulé** de
   configurations essayées jusqu'ici (tous runs confondus, pas seulement
   celles du run courant) — chaque nouveau `k`, `rr`, `fib-hi`, seuil, etc.
   testé incrémente ce compteur, même si le résultat n'est pas gardé.

   **Compteur au 2026-08-10 : 2635.** (21 avant le balayage SL/TP, + 960
   configurations dans `research_scalping.py`, + 16 pour le scalping serré
   <2h — voir `SCALPING.md` —, + 1296 pour la comparaison des familles
   d'entrée en M15, H1 et H4 — voir `RESULTATS_STRATEGIES.md`.)

   Chaque échelle de temps balayée compte pour elle-même : un balayage H4
   n'annule pas le coût statistique du balayage M15, il s'y ajoute. C'est
   pour ça que le seuil du hasard passe de 0,14 (M15) à 0,41 (H4) et qu'il
   devient très difficile de conclure quoi que ce soit sur ce jeu de données.
   La bonne réponse est plus d'années, pas un balayage de plus.

   Préférer désormais `backtest.deflated_sharpe()` à `deflated_pvalue()`.
   Šidák suppose les essais indépendants ; sur une grille dense de plusieurs
   centaines de configurations voisines c'est faux, et la p-value est écrasée
   vers 1 quoi qu'on trouve. Le DSR utilise la dispersion **réelle** des
   essais (passer `sr_trials`), et corrige en prime l'asymétrie et les queues
   épaisses. Les deux ont été calibrés empiriquement sur du bruit pur —
   `tests/test_stats.py`.

5. **Signaler les résultats négatifs.** Si une idée ne marche pas, le dire
   clairement et proposer de l'abandonner. Ne jamais ajouter de paramètres
   pour sauver une hypothèse morte. Une stratégie à espérance nulle
   correctement identifiée vaut mieux qu'une stratégie perdante habillée.

6. **Minimum ~200 trades hors échantillon** avant toute conclusion.

# Style de code

- Modules courts, fonctions pures, typage `from __future__ import annotations`.
- Pas de notebook comme source de vérité : le code vit dans `goldlab/`.
- Config dans les arguments de fonction ou un YAML, jamais en dur dans la logique.
- Commentaires en français, code en anglais.

# Pièges connus de ce jeu de données

À relire avant toute nouvelle mesure — ces trois défauts ont chacun produit des
résultats faux sans jamais lever d'erreur (détail dans `RESULTATS_STRATEGIES.md`).

1. **Le spread n'est pas comparable entre segments.** Le fichier MT5
   2022-2026 porte une vraie colonne `spread` (~6 points médians) et elle est
   utilisée ; les fichiers Dukascopy n'en ont pas et retombent sur
   `--spread` (25 points par défaut). Comparer les segments sans le dire
   revient à facturer 4 × le spread hors régime.

2. **19 % des bougies Dukascopy sont plates** (`high == low`, marché fermé),
   contre 0,02 % côté MT5. Toute cible du type « le prix monte-t-il ? »
   doit traiter une variation nulle comme **indéfinie**, jamais comme une
   baisse — sinon le modèle apprend à reconnaître le marché fermé et obtient
   un excellent score sans rien prédire.

3. **`np.nan_to_num` masque les features cassées.** Un NaN devient 0.0, donc
   « volatilité nulle » est indiscernable de « valeur manquante ». Vérifier
   `X.isna().mean()` après toute modification de `features.py`.

# Ce qu'il reste à faire

- [x] Recalculer les résultats de méta-labeling de `RESULTATS.md` (faussés par
      `htf_vol` NaN 71 % du temps). Fait : le +0,207 R devient +0,150 en
      walk-forward et +0,175 en glissant, contre +0,123 sans filtre — et un
      tirage ALÉATOIRE du même nombre de trades fait aussi bien ou mieux
      31,7 % / 15,5 % du temps. **Le méta-labeling n'apporte rien de
      démontrable**, ni avant ni après le correctif. Correction reportée dans
      `RESULTATS.md`.
- [x] Tester H1 / H4 → `research_entries.py --timeframe H4 --combine`.
      Mécanisme **confirmé** : le coût/risque est divisé par ~3,7, et
      `donchian` devient la seule famille positive (H4 TEST +0,122 R).
      Mais 8 années positives sur 14, trois années négatives consécutives
      dans le TEST, et le résultat tient à 2025-2026 — une tendance
      haussière massive, que suit un suiveur de tendance. **Pas un
      avantage.** Ne pas ré-optimiser sur cet historique : sa puissance
      statistique est consommée.
- [ ] Trouver plus d'historique (années 2000) : c'est la contrainte qui bloque
      maintenant, H4 n'offre que 23 567 barres sur 13,6 ans.
- [ ] Filtre calendrier macro (NFP, CPI, FOMC) : pas d'entrée dans la fenêtre.
      Seule idée de *recherche* encore ouverte, mais l'attente doit être basse :
      il faudrait qu'elle déplace l'espérance de ~0,14 R pour changer un signe.
- [~] ~~Étude d'ablation feature par feature.~~ **Abandonnée, et c'est un
      résultat, pas un renoncement.** L'ablation mesure la contribution de
      chaque feature à un modèle — encore faut-il que le modèle ait une
      compétence à décomposer. Or les deux consommateurs de features sont
      désormais mesurés : le prédicteur directionnel a un Brier Skill Score
      négatif sur les trois régimes, et le méta-labeleur ne bat pas un tirage
      aléatoire (31,7 % / 15,5 %). Ablater les entrées d'un modèle sans
      compétence ne peut produire qu'un classement de bruit. À rouvrir
      uniquement si un modèle montre d'abord un BSS positif.
- [x] Tester d'autres familles d'entrée que Fibonacci → `research_entries.py`,
      342 configs, 4 familles. **Les quatre échouent hors régime.** La question
      « est-ce la stratégie ou est-ce l'actif ? » est tranchée : c'est l'actif,
      à ce niveau de coûts. Voir `RESULTATS_STRATEGIES.md`.
- [x] Probabilité directionnelle calibrée → `predict_direction.py`. Brier Skill
      Score **négatif sur les trois régimes** : le modèle ne bat pas le taux de
      base. Résultat négatif, à ne pas réessayer sans changer d'échelle de temps.
- [x] Heatmap de sensibilité des paramètres (k du ZigZag, zone Fib, RR) —
      chercher un plateau, pas un pic. → `research_scalping.py`, 960 configs.
      Plateau trouvé côté stops larges ; la surface descend de façon monotone
      quand le stop se resserre. Détail dans `SCALPING.md`.
- [x] Module d'exécution live MT5 avec reconnexion auto et logs structurés.
      Time-stop, normalisation des prix, filtre de spread, **et désormais
      reconnexion auto** : `run()` ne meurt plus sur une erreur d'itération,
      elle journalise l'incident dans `<journal>.errors.jsonl`, reconnecte et
      reprend (backoff 5 s → 1 barre). Un battement de cœur est imprimé à
      chaque barre sans signal — sans lui, « rien depuis 3 jours » et « mort
      depuis 3 jours » s'affichent pareil. **Tâche d'ingénierie, pas de
      recherche** : elle rend le bot fiable, elle ne le rend pas rentable.
      N'a de sens que pour continuer à paper-trader et comparer live vs
      backtest — ce que `compare_live_backtest.py` permet déjà.
- [ ] Kill-switch : arrêt si le win rate glissant sur 50 trades décroche de la
      distribution attendue en backtest.
