#!/usr/bin/env python3
"""Analyse complete : strategie de base -> meta-labeling -> validation.

Usage :
    python run_analysis.py --csv data/XAUUSD_M15.csv
    python run_analysis.py --synthetic          # valide la plomberie
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from goldlab import backtest as bt
from goldlab.data import load_mt5_csv, load_dukascopy, synthetic_gold


def load_any(path):
    head = open(path, encoding="utf-8", errors="ignore").readline().lower()
    return load_dukascopy(path) if "timestamp" in head else load_mt5_csv(path)
from goldlab.features import build_features
from goldlab.labeling import apply_triple_barrier, sample_weights
from goldlab.model import purged_walk_forward, run_sequential
from goldlab.strategy import generate_signals

pd.set_option("display.width", 130)


def section(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--threshold", type=float, default=None,
                    help="seuil p(win) ; par defaut calibre sur la 1re moitie")
    ap.add_argument("--risk", type=float, default=0.005)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--fib-hi", type=float, default=0.618)
    ap.add_argument("--spread", type=float, default=25.0)
    ap.add_argument("--n-trials", type=int, default=1,
                    help="nombre cumule de configs testees, passe a deflated_pvalue")
    args = ap.parse_args()

    section("1. DONNEES")
    if args.csv:
        df = load_any(args.csv)
    elif args.synthetic:
        df = synthetic_gold()
    else:
        print("Passe --csv ou --synthetic"); return 1
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]} "
          f"| {(df.index[-1] - df.index[0]).days / 365.25:.1f} ans")

    section("2. SIGNAUX DE LA STRATEGIE DE BASE")
    ev = generate_signals(df, k=args.k, rr=args.rr, fib_hi=args.fib_hi)
    if ev.empty:
        print("Aucun signal."); return 1
    print(f"{len(ev)} signaux ({len(ev) / ((df.index[-1] - df.index[0]).days / 365.25):.0f}/an)")

    section("3. RESOLUTION (triple barriere, couts inclus)")
    ev = apply_triple_barrier(df, ev, spread_points=args.spread)
    ev["w"] = sample_weights(ev, df)
    print(ev["reason"].value_counts().to_string())
    print(f"\nWin rate brut : {ev['label'].mean():.1%} | Esperance : {ev['R'].mean():+.4f} R")

    base_curve = bt.equity_curve(ev, risk_per_trade=args.risk)
    base_m = bt.metrics(base_curve)
    print("\n--- Strategie SEULE (sans IA) ---")
    for k, v in base_m.items():
        print(f"  {k:<18} {v}")
    print("  " + str(bt.deflated_pvalue(ev["R"], n_trials=args.n_trials)))

    section("4. FEATURES")
    X = build_features(df)
    print(f"{X.shape[1]} features | NaN moyen : {X.isna().mean().mean():.1%}")

    section("5. META-LABELING — 3 REGIMES D'APPRENTISSAGE")
    results = {}
    modes = [
        ("walk-forward purge (batch)", lambda: purged_walk_forward(ev, X)),
        ("reentrainement glissant", lambda: run_sequential(ev, X, mode="refit")),
        ("apprentissage incremental", lambda: run_sequential(ev, X, mode="online")),
    ]

    for name, fn in modes:
        p = fn()
        valid = p.notna()
        if valid.sum() < 50:
            print(f"\n{name}: pas assez de predictions hors echantillon."); continue

        # seuil calibre UNIQUEMENT sur la premiere moitie des predictions valides
        sub = p[valid]
        cal_end = sub.index[len(sub) // 2]
        thr = args.threshold if args.threshold is not None else \
            float(np.nanpercentile(sub.loc[:cal_end], 55))

        sel = ev[valid & (p >= thr)]
        oos = sel.loc[cal_end:]
        if len(oos) < 30:
            print(f"\n{name}: trop peu de trades apres seuil."); continue

        curve = bt.equity_curve(oos, risk_per_trade=args.risk)
        m = bt.metrics(curve)
        m["seuil"] = round(thr, 3)
        m["trades_filtres_%"] = round(100 * (1 - len(sel) / valid.sum()), 1)
        results[name] = m

        print(f"\n--- {name} ---")
        for k, v in m.items():
            print(f"  {k:<18} {v}")
        print("  " + str(bt.deflated_pvalue(oos["R"], n_trials=args.n_trials)))
        print("  MC " + str(bt.monte_carlo(oos["R"], risk=args.risk)))

    section("6. VERDICT")
    ref = ev.loc[ev.index[len(ev) // 2]:]
    print(f"Reference (tous les trades, 2e moitie) : esperance "
          f"{ref['R'].mean():+.4f} R sur {len(ref)} trades")
    for name, m in results.items():
        print(f"  {name:<30} exp={m['expectancy_R']:+.4f} R  "
              f"sharpe={m['sharpe']}  DD={m['max_dd_%']}%  n={m['n_trades']}")
    print("\nUn filtre IA n'est utile que si l'esperance en R monte NETTEMENT")
    print("au-dessus de la reference, avec un nombre de trades encore suffisant.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
