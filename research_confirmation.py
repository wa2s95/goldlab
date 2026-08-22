#!/usr/bin/env python3
"""Confirmation d'elan (RSI / MACD) et filtre calendrier macro, mesures.

Question posee : sur les entrees de retracement Fibonacci, est-ce qu'exiger
une confirmation RSI/MACD et s'interdire les fenetres d'annonce (NFP, FOMC)
deplace l'esperance ?

Protocole, regle 4 de CLAUDE.md — aucun reglage choisi sur l'ensemble des
donnees :

  - la grille de CONFIRMATION est balayee et classee UNIQUEMENT sur TRAIN
    (2022-04 -> 2024-10) ;
  - la configuration retenue est ensuite figee et mesuree sur TEST
    (2024-11 -> 2026-07), puis sur 2013-2020 et 2021, jamais consultes ;
  - les parametres de SORTIE ne bougent pas d'un cran : k=3, fib_hi=0.786,
    rr=3, stop Fibonacci plafonne a 3 ATR, time-stop 32 barres. Ce sont ceux
    de SCALPING.md §5. Seules les ENTREES varient, sinon on ne saurait pas a
    quoi attribuer une difference.

Le filtre macro est evalue a part et non fondu dans la grille : il bloque
0,2 a 0,4 % des barres, donc quelques dizaines de trades. Le melanger au
balayage de confirmation reviendrait a lui attribuer le bruit des autres.

ATTENTION au perimetre du calendrier : `data/macro_events.csv` porte les
dates FOMC a partir de 2021 et aucune date CPI (voir l'en-tete du fichier).
Sur 2013-2020, le filtre macro n'est donc qu'un filtre NFP — c'est signale
dans les tableaux plutot que corrige, parce que le corriger demanderait
d'inventer des dates.
"""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np
import pandas as pd

from goldlab.backtest import deflated_sharpe
from goldlab.macro import BROKER_TZ, DUKASCOPY_TZ, filter_events
from goldlab.research import (MAIN_CSV, OOS_CSV, TRAIN_END, apply_barriers,
                              load_any, resolve_fast, summarize)
from goldlab.strategy import generate_signals

# Sorties figees (SCALPING.md §5). Ne rien changer ici sans refaire §5.
K, FIB_HI, RR, SL_CAP_ATR, MAX_BARS = 3.0, 0.786, 3.0, 3.0, 32


def entry_grid() -> list[dict]:
    """Configurations d'ENTREE. Les combinaisons ou un parametre n'a aucun
    effet ne sont enumerees qu'une fois : compter deux fois la meme strategie
    gonflerait le compteur d'essais sans avoir teste quoi que ce soit."""
    grid: list[dict] = [{"confirm": "none", "confirm_wait": True,
                         "rsi_band": 70.0, "macd_mode": "slope"}]
    for wait in (True, False):
        for band in (45.0, 55.0, 70.0):
            grid.append({"confirm": "rsi", "confirm_wait": wait,
                         "rsi_band": band, "macd_mode": "slope"})
        for mode in ("slope", "cross"):
            grid.append({"confirm": "macd", "confirm_wait": wait,
                         "rsi_band": 70.0, "macd_mode": mode})
        for band, mode in itertools.product((45.0, 55.0, 70.0), ("slope", "cross")):
            grid.append({"confirm": "both", "confirm_wait": wait,
                         "rsi_band": band, "macd_mode": mode})
    return grid


def etiquette(cfg: dict) -> str:
    if cfg["confirm"] == "none":
        return "aucune confirmation (reference SCALPING.md §5)"
    detail = []
    if cfg["confirm"] in ("rsi", "both"):
        detail.append(f"RSI<{cfg['rsi_band']:g} et se retourne")
    if cfg["confirm"] in ("macd", "both"):
        detail.append(f"MACD {cfg['macd_mode']}")
    mode = "attend dans la zone" if cfg["confirm_wait"] else "abandonne le setup"
    return " + ".join(detail) + f" ({mode})"


def entrees(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Signaux bruts (barrieres 'fib', c'est apply_barriers qui les repositionne)."""
    return generate_signals(df, k=K, fib_hi=FIB_HI, exit_model="fib",
                            confirm=cfg["confirm"], confirm_wait=cfg["confirm_wait"],
                            rsi_band=cfg["rsi_band"], macd_mode=cfg["macd_mode"])


def resoudre(df: pd.DataFrame, cfg: dict, spread: float, data_tz: str | None,
             macro: dict | None) -> pd.DataFrame:
    ev = apply_barriers(entrees(df, cfg), "fib_cap", RR, sl_cap_atr=SL_CAP_ATR)
    if macro and data_tz:
        ev = filter_events(ev, df.index, data_tz, **macro)
    return resolve_fast(df, ev, max_bars=MAX_BARS, spread_points=spread)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=MAIN_CSV)
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--spread", type=float, default=25.0)
    ap.add_argument("--min-trades", type=int, default=200,
                    help="regle 6 de CLAUDE.md : pas de conclusion sous ~200 trades")
    ap.add_argument("--macro-before", type=int, default=30)
    ap.add_argument("--macro-after", type=int, default=30)
    args = ap.parse_args()

    macro = {"before_min": args.macro_before, "after_min": args.macro_after}

    df = load_any(args.csv)
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]}")
    print(f"train <= {args.train_end} | TEST > {args.train_end}")
    print(f"sorties figees : k={K:g} fib_hi={FIB_HI:g} rr={RR:g} "
          f"fib_cap={SL_CAP_ATR:g} ATR time-stop={MAX_BARS} barres\n")

    # --- 1. balayage des confirmations, sur TRAIN uniquement ----------------
    grid = entry_grid()
    lignes, sr_trials = [], []
    for cfg in grid:
        full = resoudre(df, cfg, args.spread, None, None)
        tr = full.loc[:args.train_end]
        s = summarize(tr)
        if s.get("n", 0) >= 30:
            R = tr["R"]
            sr_trials.append(float(R.mean() / R.std()) if R.std() > 0 else 0.0)
        lignes.append({**cfg, **s})
    grille = pd.DataFrame(lignes)
    print(f"=== BALAYAGE CONFIRMATION ({len(grid)} configurations, TRAIN seul) ===")
    cols = ["confirm", "confirm_wait", "rsi_band", "macd_mode", "n", "exp_R", "t",
            "win_%", "hold_med_bars", "timeout_%", "cost/risk"]
    classe = (grille[grille["n"] >= args.min_trades]
              .sort_values("exp_R", ascending=False))
    print(classe[cols].to_string(index=False))

    ref = next(c for c in grid if c["confirm"] == "none")
    best = classe.iloc[0][list(ref)].to_dict()
    best["confirm_wait"] = bool(best["confirm_wait"])

    # --- 2. filtre macro, sur TRAIN, applique aux deux configs --------------
    print(f"\n=== FILTRE MACRO (fenetre -{args.macro_before}/+{args.macro_after} min "
          f"autour de NFP et FOMC), TRAIN seul ===")
    for titre, cfg in (("reference", ref), ("meilleure confirmation", best)):
        sans = summarize(resoudre(df, cfg, args.spread, BROKER_TZ, None)
                         .loc[:args.train_end])
        avec = summarize(resoudre(df, cfg, args.spread, BROKER_TZ, macro)
                         .loc[:args.train_end])
        print(f"  {titre:<24} sans macro : n={sans['n']:4d} exp={sans['exp_R']:+.4f} "
              f"| avec macro : n={avec['n']:4d} exp={avec['exp_R']:+.4f} "
              f"(-{sans['n'] - avec['n']} trades)")

    # --- 3. configs figees, mesurees ailleurs ------------------------------
    segments = {"train (choix)": (None, args.train_end),
                "TEST (jamais utilise)": (args.train_end, None)}
    a_comparer = [
        ("A. reference — aucune confirmation, aucun filtre", ref, None),
        ("B. reference + filtre macro", ref, macro),
        (f"C. {etiquette(best)}", best, None),
        (f"D. {etiquette(best)} + filtre macro", best, macro),
    ]

    print(f"\n{'=' * 78}\n=== CONFIGS FIGEES, MESUREES AILLEURS ===\n{'=' * 78}")
    for titre, cfg, mac in a_comparer:
        full = resoudre(df, cfg, args.spread, BROKER_TZ, mac)
        print(f"\n--- {titre} ---")
        print(pd.DataFrame([{"segment": n, **summarize(full.loc[lo:hi])}
                            for n, (lo, hi) in segments.items()]).to_string(index=False))

    for path in OOS_CSV:
        try:
            d2 = load_any(path)
        except FileNotFoundError:
            print(f"\n(absent : {path})")
            continue
        nfp_seul = d2.index[0].year < 2021
        print(f"\n{'=' * 78}\n=== HORS REGIME : {path.split('/')[-1]} "
              f"({len(d2):,} barres, {d2.index[0].date()} -> {d2.index[-1].date()})\n"
              f"    spread suppose = {args.spread:g} points, aucune reoptimisation"
              + ("\n    calendrier : NFP seulement (pas de dates FOMC avant 2021)"
                 if nfp_seul else "") + f"\n{'=' * 78}")
        for titre, cfg, mac in a_comparer:
            r = summarize(resoudre(d2, cfg, args.spread, DUKASCOPY_TZ, mac))
            if "exp_R" not in r:
                print(f"  {titre:<52} n={r['n']} — sous le seuil de mesure")
                continue
            print(f"  {titre:<52} exp={r['exp_R']:+.4f} t={r['t']:+6.2f} "
                  f"n={r['n']:5d} win={r['win_%']:.1f}%")

    # --- 4. sanction statistique -------------------------------------------
    print(f"\n{'=' * 78}\n=== SANCTION STATISTIQUE ===\n{'=' * 78}")
    R_test = resoudre(df, best, args.spread, BROKER_TZ, macro).loc[args.train_end:]["R"]
    d = deflated_sharpe(R_test, sr_trials=np.array(sr_trials))
    print(f"configuration D sur TEST : n={len(R_test)}, "
          f"exp={R_test.mean():+.4f} R")
    for k, v in d.items():
        print(f"  {k} = {v}")
    print("\nOn ne conclut a un avantage que si dsr > 0.95.")
    print(f"\nn_trials de ce balayage : {len(grid)} configurations d'entree "
          f"+ 2 variantes de filtre macro = {len(grid) + 2}. "
          f"A ajouter au compteur cumule de CLAUDE.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
