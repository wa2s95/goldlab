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

# Ce qu'il reste à faire

- [ ] Brancher les vraies données MT5 (5–10 ans de M15) et refaire tourner
      l'analyse complète.
- [ ] Filtre calendrier macro (NFP, CPI, FOMC) : pas d'entrée dans la fenêtre.
- [ ] Étude d'ablation feature par feature.
- [ ] Heatmap de sensibilité des paramètres (k du ZigZag, zone Fib, RR) —
      chercher un plateau, pas un pic.
- [ ] Module d'exécution live MT5 avec reconnexion auto et logs structurés.
- [ ] Kill-switch : arrêt si le win rate glissant sur 50 trades décroche de la
      distribution attendue en backtest.
