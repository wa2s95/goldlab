#!/usr/bin/env python3
"""Calibration des barrieres SL/TP pour un regime de scalping.

Question posee : a quelle distance placer SL et TP pour que les trades se
resolvent en minutes/heures plutot qu'en jours, sans que le spread mange
l'esperance ?

Protocole (regle 4 de CLAUDE.md : aucun reglage choisi sur l'ensemble des
donnees) :

  - la grille est balayee et le gagnant choisi UNIQUEMENT sur le segment
    TRAIN (2022-04 -> 2024-10) ;
  - le meme jeu de parametres, fige, est ensuite mesure sur TEST
    (2024-11 -> 2026-07) puis sur deux regimes de marche entierement
    differents (2013-2020, 2021) qui n'ont servi a rien dans le choix ;
  - le nombre de configurations essayees est imprime, a reporter dans
    --n-trials de run_analysis.py.

Les ENTREES ne sont jamais touchees : meme ZigZag, meme zone Fibonacci, meme
bougie de confirmation, meme sens. Seul le placement des barrieres et la
duree maximale de detention varient.
"""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np
import pandas as pd

from goldlab.labeling import apply_triple_barrier
from goldlab.research import (POINT_VALUE, SLIPPAGE_POINTS, load_any,
                              resolve_fast, summarize)
from goldlab.strategy import generate_signals
from goldlab.research import apply_barriers as _place_barriers


def self_check(df: pd.DataFrame) -> None:
    """Prouve que resolve_fast == apply_triple_barrier sur une config reelle."""
    ev = generate_signals(df.iloc[:20_000], k=2.0, rr=2.0)
    ref = apply_triple_barrier(df.iloc[:20_000], ev, max_bars=32)
    fast = resolve_fast(df.iloc[:20_000], ev, max_bars=32)
    same_reason = (ref["reason"].to_numpy() == fast["reason"].to_numpy()).all()
    max_dR = float(np.abs(ref["R"].to_numpy() - fast["R"].to_numpy()).max())
    print(f"self-check sur {len(ev)} trades : reasons identiques={same_reason} "
          f"| ecart max sur R={max_dR:.2e}")
    assert same_reason and max_dR < 1e-9, "resolve_fast diverge de apply_triple_barrier"


# --------------------------------------------------------------------------
def apply_barriers(base: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Adaptateur : `cfg` en dict vers la signature partagee."""
    return _place_barriers(base, cfg["model"], cfg["rr"],
                           sl_atr=cfg.get("sl_atr", np.nan),
                           sl_cap_atr=cfg.get("sl_cap_atr", np.nan))


def base_entries(df: pd.DataFrame, k: float, fib_hi: float, verbose: bool = False) -> pd.DataFrame:
    ev = generate_signals(df, k=k, fib_hi=fib_hi, exit_model="fib")
    if verbose:
        annees = (df.index[-1] - df.index[0]).days / 365.25
        print(f"  k={k} fib_hi={fib_hi} : {len(ev)} entrees ({len(ev) / annees:.0f}/an, "
              f"{len(ev) / (annees * 252):.1f}/jour de bourse)")
    return ev


def sweep(df: pd.DataFrame, train_end: str, ks, fib_his,
          sl_atrs, sl_caps, rrs, max_barss, spread_points: float) -> pd.DataFrame:
    rows = []
    for k, fib_hi in itertools.product(ks, fib_his):
        base = base_entries(df, k, fib_hi, verbose=True)
        variants = (
            [{"model": "atr", "sl_atr": s, "sl_cap_atr": np.nan} for s in sl_atrs]
            + [{"model": "fib_cap", "sl_atr": np.nan, "sl_cap_atr": c} for c in sl_caps]
            + [{"model": "fib", "sl_atr": np.nan, "sl_cap_atr": np.nan}]
        )
        for v, rr in itertools.product(variants, rrs):
            cfg = {"k": k, "fib_hi": fib_hi, "rr": rr, **v}
            ev = apply_barriers(base, cfg)
            for max_bars in max_barss:
                full = resolve_fast(df, ev, max_bars=max_bars, spread_points=spread_points)
                rows.append({**cfg, "max_bars": max_bars,
                             **summarize(full.loc[:train_end])})
    return pd.DataFrame(rows)


def evaluate(df: pd.DataFrame, cfg: dict, spread_points: float,
             segments: dict[str, tuple[str | None, str | None]]) -> pd.DataFrame:
    """Applique UNE config figee et rend les metriques par segment."""
    base = base_entries(df, cfg["k"], cfg["fib_hi"])
    ev = apply_barriers(base, cfg)
    full = resolve_fast(df, ev, max_bars=int(cfg["max_bars"]), spread_points=spread_points)
    return pd.DataFrame([{"segment": n, **summarize(full.loc[lo:hi])}
                         for n, (lo, hi) in segments.items()])


def label(cfg: dict) -> str:
    if cfg["model"] == "atr":
        détail = f"SL={cfg['sl_atr']:g} ATR"
    elif cfg["model"] == "fib_cap":
        détail = f"SL=fib plafonne a {cfg['sl_cap_atr']:g} ATR"
    else:
        détail = "SL=fib 78.6%"
    return (f"{détail}, TP={cfg['rr']:g} R, time-stop={int(cfg['max_bars'])} barres "
            f"({int(cfg['max_bars']) * 15 / 60:g} h), k={cfg['k']:g}, fib_hi={cfg['fib_hi']:g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="data/XAUUSD_M15_202204200100_202607240200.csv",
                    help="jeu principal, celui qui porte le split train/test")
    ap.add_argument("--oos-csv", nargs="*", default=[
        "data/xauusd-m15-bid-2013-01-01-2020-12-31.csv",
        "data/xauusd-m15-bid-2021-01-01-2022-04-19.csv"],
        help="jeux hors regime, jamais utilises pour choisir quoi que ce soit")
    ap.add_argument("--train-end", default="2024-10-31")
    ap.add_argument("--spread", type=float, default=25.0,
                    help="spread suppose quand le fichier n'a pas la colonne")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-hold", type=int, default=32,
                    help="contrainte scalping : 90%% des trades doivent se resoudre "
                         "en moins de N barres (32 barres M15 = 8 h)")
    ap.add_argument("--min-trades", type=int, default=200,
                    help="regle 6 de CLAUDE.md : pas de conclusion sous ~200 trades")
    args = ap.parse_args()

    df = load_any(args.csv)
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]}")
    print(f"train <= {args.train_end} | test > {args.train_end}\n")

    self_check(df)

    sl_atrs = [0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
    sl_caps = [1.0, 1.5, 2.0, 2.5, 3.0]
    rrs = [1.0, 1.5, 2.0, 3.0]
    max_barss = [4, 8, 16, 32, 96]
    ks = [2.0, 3.0]
    fib_his = [0.618, 0.786]

    print("\n=== BALAYAGE (segment TRAIN uniquement) ===")
    grid = sweep(df, args.train_end, ks, fib_his, sl_atrs, sl_caps, rrs,
                 max_barss, args.spread)
    n_trials = len(grid)
    print(f"\n{n_trials} configurations evaluees sur le train.")

    cols = ["model", "k", "fib_hi", "sl_atr", "sl_cap_atr", "rr", "max_bars",
            "n", "exp_R", "t", "win_%", "hold_med_bars", "hold_p90", "tp_%",
            "timeout_%", "cost/risk", "risk_$"]
    ranked = (grid[grid["n"] >= args.min_trades]
              .sort_values("exp_R", ascending=False))[cols]

    print(f"\n--- top {args.top} sur TRAIN, sans contrainte de duree ---")
    print(ranked.head(args.top).to_string(index=False))
    print("\n--- les 5 pires : ce que coute vraiment un stop tres serre ---")
    print(ranked.tail(5).to_string(index=False))

    scalp = ranked[ranked["hold_p90"] <= args.max_hold]
    print(f"\n--- top {args.top} sur TRAIN sous contrainte SCALPING "
          f"(90% des trades resolus en <= {args.max_hold} barres = "
          f"{args.max_hold * 15 / 60:g} h) ---")
    print(scalp.head(args.top).to_string(index=False) if len(scalp) else "  aucune config.")

    best = ranked.iloc[0].to_dict()
    best_scalp = scalp.iloc[0].to_dict() if len(scalp) else None

    segments = {
        "train": (None, args.train_end),
        "TEST (jamais utilise)": (args.train_end, None),
        "tout": (None, None),
    }
    avant = {"model": "fib", "k": 2.0, "fib_hi": 0.618, "rr": 2.0,
             "sl_atr": np.nan, "sl_cap_atr": np.nan, "max_bars": 192}
    avant_papier = {"model": "fib", "k": 3.0, "fib_hi": 0.786, "rr": 3.0,
                    "sl_atr": np.nan, "sl_cap_atr": np.nan, "max_bars": 192}

    print(f"\n{'=' * 78}\n=== CONFIGS FIGEES, MESUREES AILLEURS ===\n{'=' * 78}")
    a_comparer = [
        ("AVANT — reglages live actuels", avant),
        ("AVANT — reglages RESULTATS.md", avant_papier),
        ("APRES — meilleur sur train, sans contrainte", best),
    ]
    if best_scalp is not None:
        a_comparer.append(("APRES — meilleur sous contrainte scalping", best_scalp))

    for titre, cfg in a_comparer:
        print(f"\n--- {titre} ---\n    {label(cfg)}")
        print(evaluate(df, cfg, args.spread, segments).to_string(index=False))

    for path in args.oos_csv:
        try:
            d2 = load_any(path)
        except FileNotFoundError:
            print(f"\n(absent : {path})")
            continue
        print(f"\n{'=' * 78}\n=== HORS REGIME : {path.split('/')[-1]} "
              f"({len(d2):,} barres, {d2.index[0].date()} -> {d2.index[-1].date()})\n"
              f"    spread suppose = {args.spread:g} points, aucune reoptimisation\n{'=' * 78}")
        seg = {"tout": (None, None)}
        for titre, cfg in a_comparer:
            res = evaluate(d2, cfg, args.spread, seg).iloc[0]
            print(f"  {titre:<45} exp={res['exp_R']:+.4f} t={res['t']:+6.2f} "
                  f"n={res['n']:5d} hold_p90={res['hold_p90']:3d} cost/risk={res['cost/risk']:.3f}")

    print(f"\n{'=' * 78}")
    print(f"n_trials de ce balayage : {n_trials}. Cumule avec les 21 deja comptees "
          f"dans RESULTATS.md : {n_trials + 21} — c'est cette valeur qu'il faut "
          f"passer a run_analysis.py --n-trials.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
