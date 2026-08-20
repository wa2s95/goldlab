# goldlab — laboratoire de recherche XAUUSD

Pipeline complet pour tester honnêtement une stratégie sur l'or, et pour
mesurer si une couche d'IA lui apporte réellement quelque chose.

Ce n'est pas un bot clé en main. C'est l'outil qui te dit si ton bot vaut
quelque chose — ce qui est plus utile, et bien plus rare.

## Installation

```bash
pip install pandas numpy scipy scikit-learn lightgbm matplotlib pytest streamlit
```

## Utilisation

```bash
# 1. Valider la plomberie sur données synthétiques
python run_analysis.py --synthetic

# 2. Analyse réelle sur ton export MT5
python run_analysis.py --csv data/XAUUSD_M15.csv

# 3. Tests anti-fuite (à lancer après CHAQUE modification des features)
python -m pytest tests/ -q

# 4. Dashboard de suivi du journal live (lecture seule, n'envoie aucun ordre)
streamlit run dashboard.py
```

### Dashboard live (`dashboard.py`)

Mini application de suivi de `live_signals.jsonl`, en trois onglets :

- **Vue d'ensemble** : signaux journalisés, statut d'exécution (filled /
  paper / skipped / rejected), risque en multiples d'ATR, table des derniers
  signaux.
- **Risque journalier** : R cumulé du jour (lu depuis `*.state.json`) contre
  la limite de perte journalière.
- **Kill-switch (win rate glissant)** : résout chaque signal exécuté avec
  `research.resolve_fast` (le même résolveur causal que le backtest, jamais
  réimplémenté) sur un CSV historique fourni, puis compare le win rate
  glissant sur les N derniers trades **résolus** à l'intervalle attendu sous
  l'hypothèse backtest. C'est le critère du kill-switch listé dans
  `CLAUDE.md` — affiché ici en suivi, pas encore branché en arrêt
  automatique.

### Exporter les données depuis MT5

MetaTrader 5 → `Affichage > Symboles` → onglet `Barres` → choisir XAUUSD,
période M15, la plage la plus longue disponible → `Exporter`.
Chez la plupart des brokers on obtient 5 à 10 ans. Sinon, `Outils > Options >
Graphiques` → monter « Max. barres dans l'historique » puis re-télécharger.

## Architecture

| Module | Rôle |
|---|---|
| `data.py` | chargement export MT5, générateur synthétique à régimes de volatilité |
| `features.py` | 26 features **causales** (ATR, ADX, RSI, Hurst, z-scores, MTF, sessions) |
| `strategy.py` | ZigZag ATR causal + signaux Fibonacci (50–61.8 %) ; 3 modèles de sortie (`fib`, `atr`, `fib_cap`) |
| `labeling.py` | triple barrière avec coûts réels + poids d'unicité |
| `model.py` | meta-labeler : walk-forward purgé / réentraînement glissant / incrémental |
| `backtest.py` | equity en risque fixe, coupe-circuits, métriques, Monte Carlo, p-value dégonflée |
| `strategies.py` | **registre de stratégies d'entrée** interchangeables (`donchian`, `meanrev`, `ma_pullback`, `fib`) au schéma commun |
| `proba.py` | probabilité directionnelle calibrée + Brier Skill Score, fiabilité, seuil de rentabilité |
| `research.py` | socle de recherche : résolveur vectorisé (prouvé équivalent à la référence), segments |
| `live.py` | paper-trading / démo MT5 : time-stop, filtre de spread, garde-fous |
| `research_scalping.py` | calibrage SL/TP train/test sur 960 configurations |
| `research_entries.py` | comparaison des 4 familles d'entrée, 342 configurations |
| `predict_direction.py` | rapport « données pertinentes » + « % de hausse » et ce qu'il vaut |
| `tests/` | anti-look-ahead, modèles de sortie, équivalence du résolveur, **calibration des tests statistiques eux-mêmes** |

## Les trois choix méthodologiques qui comptent

**1. Meta-labeling plutôt que prédiction de direction.** Le modèle ne prédit
pas où va l'or. Il prédit si un signal *déjà généré* par la stratégie
Fibonacci a des chances d'atteindre son TP. Problème beaucoup plus facile,
classes beaucoup plus équilibrées, et surtout : quand le modèle se trompe, on
prend un trade médiocre — on ne prend pas un trade à contresens.

**2. Le délai d'apprentissage est respecté.** Un trade ouvert aujourd'hui peut
mettre 48 h à se résoudre. Tant qu'il n'est pas clôturé, son étiquette
n'existe pas et le modèle ne peut pas apprendre de lui. `run_sequential()`
maintient une file d'attente explicite des trades en cours. C'est la fuite la
plus fréquente dans les projets « IA qui apprend en temps réel » — et elle
suffit à transformer une stratégie perdante en backtest spectaculaire.

**3. Le seuil de décision est calibré hors échantillon.** Choisir le seuil de
probabilité sur toutes les données est une forme discrète de triche. Ici il
est fixé sur la première moitié des prédictions et évalué sur la seconde.

## Lire les résultats

Regarde dans cet ordre :

1. **Espérance en R du filtre vs référence.** Si le filtre IA ne fait pas
   nettement mieux que « prendre tous les trades », il ne sert à rien.
2. **Nombre de trades hors échantillon.** En dessous de ~200, aucune
   conclusion n'est possible, quel que soit le Sharpe affiché.
3. **`p_value_deflated`.** Passe `n_trials` = nombre de configurations que tu
   as essayées. Si tu as testé 50 variantes, une p-value brute de 0.03 ne vaut
   rien.
4. **`dd_p95` du Monte Carlo.** C'est le drawdown auquel tu dois te préparer
   psychologiquement, pas celui du backtest.

Si les trois modes d'apprentissage donnent des résultats très différents, ce
n'est pas que l'un est « meilleur » : c'est que le signal est trop faible pour
être stable. C'est une information, et c'est souvent la bonne.

## Résultats

Hypothèse **rejetée** après test sur 12,3 ans et trois régimes de marché.

| période | régime | espérance par trade |
|---|---|---|
| 2013–2020 | krach puis range | −0,101 R |
| 2021–avr. 2022 | range | −0,114 R |
| 2022–2026 | marché haussier | +0,098 R |

Une seule période positive, et c'est le marché haussier : la stratégie captait
la tendance, pas une inefficience exploitable.

Le détail complet du raisonnement — y compris le désalignement d'objectif du
meta-labeler, qui sélectionnait systématiquement les pires trades — est dans
[RESULTATS.md](RESULTATS.md).

Le recalibrage des barrières SL/TP pour un régime court, et pourquoi resserrer
les stops dégrade l'espérance de façon monotone sur les quatre segments, est
dans [SCALPING.md](SCALPING.md).

Restait une ambiguïté : l'échec venait-il de *cette* stratégie, ou de l'actif ?
Trois familles d'entrée structurellement différentes (suivi de tendance, retour
à la moyenne, repli sur moyenne mobile) ont été mises en concurrence sur la même
machinerie. **Les quatre échouent hors régime**, et un prédicteur de direction
calibré obtient un Brier Skill Score **négatif sur les trois régimes** — il ne
bat pas le taux de base. La question est tranchée : c'est l'actif à ce niveau de
coûts, pas la stratégie. Détail, plus trois défauts silencieux du pipeline
corrigés au passage, dans
[RESULTATS_STRATEGIES.md](RESULTATS_STRATEGIES.md).

Sur données synthétiques (bruit + coûts), le pipeline ne trouve aucun alpha.
**C'est le résultat attendu et c'est la preuve qu'il ne ment pas.** Un
framework qui trouve de l'alpha dans du bruit est un framework cassé.
