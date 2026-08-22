# Lancer le bot XAUUSD en scalping

## Avant de commencer

**Prérequis absolus :**
1. MetaTrader 5 lancé et connecté à un compte démo
2. XAUUSD visible dans le Market Watch
3. Python 3.9+ avec les dépendances installées :
   ```bash
   pip install pandas numpy scipy scikit-learn lightgbm MetaTrader5
   ```

**Important :** Le bot refusera de passer des ordres sur un compte réel, même avec
`--live-orders`. C'est un garde-fou non contournable.

---

## Lancement rapide

### Option 1 : double-cliquer (Windows)

Fichier → `run_bot_scalping.bat`

Aucun paramètre supplémentaire, configuration scalping par défaut (32 barres de time-stop, 8 % de spread max).

### Option 2 : PowerShell (flexible)

```powershell
.\run_bot_scalping.ps1                    # paper-trading
.\run_bot_scalping.ps1 -MaxHoldBars 16   # time-stop 4h au lieu de 8h
.\run_bot_scalping.ps1 -LiveOrders        # ordres RÉELS (démo)
.\run_bot_scalping.ps1 -Confirmation rsi  # second avis d'élan (non recommandé, voir MACRO.md)
.\run_bot_scalping.ps1 -NoMacroFilter     # autoriser les entrées sur NFP/FOMC
```

### Option 3 : ligne de commande (maîtrise complète)

```bash
python -m goldlab.live \
  --k 3 \
  --rr 3 \
  --fib-hi 0.786 \
  --exit-model fib_cap \
  --sl-cap-atr 3.0 \
  --max-hold-bars 32 \
  --max-spread-ratio 0.08 \
  --risk-pct 0.005
```

Ajoutez `--live-orders` pour passer des ordres réels (démo seulement).

---

## Comprendre la sortie

Chaque bougie clôturée, le bot affiche :

```
[2026-07-27 12:45:00] long entry=4074.69 sl=4071.42 tp=4081.22 -> paper
[2026-07-27 13:00:00] short entry=4082.28 sl=4095.81 tp=4055.21 -> skipped (position déjà ouverte)
[2026-07-27 13:15:00] long entry=4079.15 sl=4076.18 tp=4085.12 -> rejected (spread 52 > 8%)
```

**Statuts :**
- `paper` — signal journalisé, ordre NON envoyé (mode défaut)
- `filled` — ordre exécuté sur le broker
- `skipped` — position ouverte, limite de perte du jour, ou **fenêtre d'annonce macro**
  (le motif est écrit en clair : `fenetre macro nfp (-30/+30 min)`)
- `rejected` — spread trop large, SL/TP invalides, ou autre raison

**Fichier journal :** `live_signals_scalp_YYYYMMDD_HHMMSS.jsonl`

Chaque ligne est un signal au format JSON :
```json
{
  "timestamp": "2026-07-27T12:45:00",
  "side": "long",
  "entry": 4074.69,
  "sl": 4071.42,
  "tp": 4081.22,
  "risk": 3.27,
  "atr_entry": 3.41,
  "risk_atr": 0.96,
  "order": {"status": "paper"}
}
```

---

## Paramètres principaux

| paramètre | valeur | description |
|---|---|---|
| `--max-hold-bars` | 32 | fermeture auto après N barres M15 (32 = 8 h). Doit valoir le `max_bars` du backtest. |
| `--max-spread-ratio` | 0.08 | refuse une entrée si spread > 8 % du risque. Seuil de rentabilité ≈ 10-12 %. |
| `--risk-pct` | 0.005 | risque par trade = 0,5 % du solde du compte (standard) |
| `--sl-cap-atr` | 3.0 | plafond du stop Fibonacci (coupe la queue de distribution) |
| `--daily-loss-limit` | -2.0 | arrête les entrées si le R du jour ≤ -2 R |
| `--max-positions` | 1 | une seule position ouverte à la fois |
| `--macro-before` / `--macro-after` | 30 / 30 | minutes bloquées autour du NFP et du FOMC (`--no-macro-filter` pour désactiver) |
| `--confirm` | none | confirmation d'élan `rsi` / `macd` / `both`. **Mesurée : ne bat pas `none` hors échantillon** (`MACRO.md`) |

Voir `python -m goldlab.live --help` pour l'intégralité.

---

## Vérifier que le bot correspond au backtest

Après quelques jours de paper-trading :

```bash
python compare_live_backtest.py \
  --journal live_signals_scalp_YYYYMMDD_HHMMSS.jsonl \
  --csv data/XAUUSD_M15_202204200100_202607240200.csv
```

Les signaux du journal doivent correspondre exactement à ceux du backtest sur la même période
(timestamp, side, entry, sl, tp).

---

## Questions fréquentes

**Q : le bot se bloque sur « Impossible de sélectionner XAUUSD »**
→ XAUUSD ne figure pas dans ton Market Watch. Clique droit sur Market Watch → Symboles,
cherche XAUUSD, coche la case.

**Q : pourquoi si peu de trades ?**
→ L'or XAUUSD ne produit qu'environ 550 signaux/an à 4 h de détention. Avec le filtre
de spread et le time-stop, 20-30 % sont ignorés.

**Q : le bot n'a passé AUCUN trade de la journée, même pas un signal journalisé**
→ Si le journal ne contient que des battements de cœur (`pas de signal`), ce n'est
pas le marché. Vérifie d'abord que tu tournes sur une version postérieure au
2026-08-17 : entre le 14 et le 17 août, la stratégie ne pouvait structurellement
plus produire de signal sur la dernière barre close, la seule que le live regarde
(`MACRO.md` §1). Le test de non-régression est
`tests/test_strategies.py::test_signal_disponible_des_la_cloture_de_sa_barre`.

**Q : comment passer à des ordres réels ?**
→ `./run_bot_scalping.ps1 -LiveOrders` ou `python -m goldlab.live ... --live-orders`.
Le bot vérifie que le compte est en DÉMO et s'arrête sinon.

**Q : le bot refuse tous les ordres avec "distance SL/TP < SYMBOL_TRADE_STOPS_LEVEL"**
→ Le broker impose une distance minimum entre l'entry et les stops (souvent 50-100 points).
Les calculs de backtest supposent une distance plus serrée. Augmenter `--sl-cap-atr` ou
accepter de perdre ces signaux.

---

## Résultats attendus

Sur 2022-2026 (TEST), configuraton retenue :
- **Espérance** : +0,087 R par trade (avant coûts réels du broker)
- **Win rate** : 38 %
- **Détention médiane** : 3 h 45, **p90 : 8 h**
- **Timeout** : 29 % (arrivée du time-stop)

**Attention :** sur hors-régimes (2013-2020, 2021), espérance = −0,139 R. Pas
de signal exploitable à long terme, pas d'edge. Cette stratégie **ne gagne que
pendant les périodes haussières exceptionnelles**.

Voir `SCALPING.md` pour le détail complet.

---

## Arrêter et nettoyer

- **Ctrl+C** dans le terminal
- Les journaux s'accumulent ; les vieux peuvent être archivés ou supprimés
- Les ordres déjà placés sur MT5 restent ouverts — à fermer manuellement

---

## Troubleshooting

```bash
# Tests de régression (à relancer après toute modif)
python -m pytest tests/ -q

# Vérifier que live = backtest sur une période donnée
python compare_live_backtest.py \
  --journal live_signals_scalp_*.jsonl \
  --csv data/XAUUSD_M15_202204200100_202607240200.csv

# Relancer la grille de calibrage (long, optionnel)
python research_scalping.py --train-end 2024-10-31

# Benchmark le bot live par rapport au backtest
python run_analysis.py --csv data/XAUUSD_M15_202204200100_202607240200.csv \
  --k 3 --rr 3 --fib-hi 0.786 --n-trials 2635
```
