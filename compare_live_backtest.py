#!/usr/bin/env python3
"""Verifie que le journal de live.py correspond EXACTEMENT au backtest.

Relit le journal JSON produit par goldlab/live.py, rejoue generate_signals()
sur un historique couvrant la meme periode (avec les memes parametres), et
compare signal par signal (timestamp, side, entry, sl, tp).

Usage :
    python compare_live_backtest.py --journal live_signals.jsonl --csv data/XAUUSD_M15.csv
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from goldlab.data import load_dukascopy, load_mt5_csv
from goldlab.strategy import generate_signals

SIDE_NAME = {1: "long", -1: "short"}


def load_any(path: str) -> pd.DataFrame:
    head = open(path, encoding="utf-8", errors="ignore").readline().lower()
    return load_dukascopy(path) if "timestamp" in head else load_mt5_csv(path)


def load_journal(path: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    cols = ["timestamp", "side", "entry", "sl", "tp"]
    if not rows:
        return pd.DataFrame(columns=cols).set_index("timestamp")
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df.set_index("timestamp").sort_index()[cols[1:]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", required=True, help="journal JSON produit par live.py")
    ap.add_argument("--csv", required=True, help="historique couvrant la periode du journal")
    # Ces defauts doivent suivre ceux de live.py, sinon la comparaison echoue
    # pour une raison qui n'a rien a voir avec une divergence live/backtest.
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--rr", type=float, default=3.0)
    ap.add_argument("--fib-hi", type=float, default=0.786)
    ap.add_argument("--exit-model", default="fib_cap", choices=("fib", "atr", "fib_cap"))
    ap.add_argument("--sl-atr", type=float, default=1.5)
    ap.add_argument("--sl-cap-atr", type=float, default=3.0)
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="tolerance flottante sur entry/sl/tp (arrondis JSON)")
    args = ap.parse_args()

    live = load_journal(args.journal)
    if live.empty:
        print("Journal vide : rien a comparer.")
        return 1

    df = load_any(args.csv)
    ref = generate_signals(df, k=args.k, rr=args.rr, fib_hi=args.fib_hi,
                           exit_model=args.exit_model, sl_atr=args.sl_atr,
                           sl_cap_atr=args.sl_cap_atr)
    ref = ref.loc[(ref.index >= live.index.min()) & (ref.index <= live.index.max())]
    ref = pd.DataFrame({
        "side": ref["side"].map(SIDE_NAME),
        "entry": ref["entry"], "sl": ref["sl"], "tp": ref["tp"],
    }, index=ref.index)

    ok = True

    only_live = live.index.difference(ref.index)
    if len(only_live):
        ok = False
        print(f"Signaux presents en live mais absents du backtest ({len(only_live)}) :")
        for t in only_live:
            print(f"  {t}")

    only_ref = ref.index.difference(live.index)
    if len(only_ref):
        ok = False
        print(f"Signaux du backtest absents du journal live ({len(only_ref)}) :")
        for t in only_ref:
            print(f"  {t}")

    common = live.index.intersection(ref.index)
    for t in common:
        a, b = live.loc[t], ref.loc[t]
        if a["side"] != b["side"]:
            ok = False
            print(f"{t} : side different (live={a['side']} backtest={b['side']})")
            continue
        for col in ("entry", "sl", "tp"):
            if not np.isclose(a[col], b[col], atol=args.tol, rtol=0):
                ok = False
                print(f"{t} : {col} different (live={a[col]} backtest={b[col]})")

    print(f"\n{len(common)}/{len(live)} signaux du journal compares au backtest.")
    if ok:
        print("OK : le journal live correspond exactement au backtest sur cette periode.")
    else:
        print("ECHEC : divergence entre live et backtest, voir details ci-dessus.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
