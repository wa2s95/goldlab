#!/usr/bin/env python3
"""Entree strictement DANS la zone Fibonacci, mesuree.

Question posee (audit du 2026-08-22). L'en-tete de `strategy.py` decrit
« retracement en zone 50-61,8 % -> bougie de confirmation -> entree ». Le code
teste le contact de la zone sur la MECHE (`low <= z_hi`) mais entre au CLOSE —
et la bougie de confirmation etant haussiere, son close est en haut de la
bougie. Sur XAUUSD M15 2022-2026, config de production, **58,4 % des entrees
sont moins profondes que 0,50** ; la mediane tombe a 0,479 et le minimum a
0,015, c'est-a-dire une entree collee au sommet de l'impulsion.

Ce n'est pas cosmetique : le risque vaut `(0,786 - profondeur) x jambe`. Une
entree a 0,015 risque 0,771 x jambe la ou la mediane risque 0,307 — 2,5 fois
plus. L'hypothese testee ici est donc precise, et elle etait formulee AVANT de
regarder le TEST :

    exiger le close dans la zone reduit le risque par trade, donc le rapport
    cout/risque, donc — si le mecanisme de SCALPING.md §4 est le bon —
    ameliore l'esperance.

PROTOCOLE, regle 4 de CLAUDE.md
------------------------------
UNE seule configuration nouvelle est testee (`entry_in_zone=True`). Il n'y a
pas de grille, donc rien a « choisir sur le train » : le train sert a regarder,
le TEST a trancher, et 2013-2020 / 2021 a verifier que ca survit a un
changement de regime.

Les bornes de la zone ne sont PAS balayees. `fib_lo=0,50` et `fib_hi=0,786`
viennent de SCALPING.md §5 et la puissance statistique de cet historique est
deja consommee : les rebalayer produirait un pic, pas un avantage.

Les sorties ne bougent pas d'un cran : k=3, fib_hi=0,786, rr=3, stop Fibonacci
plafonne a 3 ATR, time-stop 32 barres. Seule l'ENTREE varie, sinon on ne saurait
pas a quoi attribuer une difference.

COMPTEUR D'ESSAIS : +1 configuration. 2660 -> 2661.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats

from goldlab.backtest import deflated_sharpe
from goldlab.research import (MAIN_CSV, OOS_CSV, TRAIN_END, apply_barriers,
                              load_any, resolve_fast, summarize)
from goldlab.strategy import generate_signals

# Sorties figees (SCALPING.md §5). Ne rien changer ici sans refaire §5.
K, FIB_HI, RR, SL_CAP_ATR, MAX_BARS = 3.0, 0.786, 3.0, 3.0, 32

CONFIGS = [("A. reference (mèche dans la zone, entree au close)", False),
           ("B. close dans la zone (--entry-in-zone)", True)]


def resoudre(df: pd.DataFrame, in_zone: bool, spread: float) -> pd.DataFrame:
    """Signaux -> barrieres figees -> triple barriere. Une seule variable."""
    base = generate_signals(df, k=K, fib_hi=FIB_HI, exit_model="fib",
                            entry_in_zone=in_zone)
    ev = apply_barriers(base, "fib_cap", RR, sl_cap_atr=SL_CAP_ATR)
    return resolve_fast(df, ev, max_bars=MAX_BARS, spread_points=spread)


def ligne(nom: str, res: pd.DataFrame) -> dict:
    s = summarize(res)
    if "exp_R" not in s:
        return {"config": nom, "n": s.get("n", 0)}
    return {"config": nom, **s,
            "prof_med": round(float(res["fib_depth"].median()), 3)
            if "fib_depth" in res.columns else np.nan}


def ecart(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Welch : les deux jeux de trades ne sont PAS apparies (voir §decomposition)."""
    if len(a) < 30 or len(b) < 30:
        return np.nan, np.nan
    t, p = stats.ttest_ind(b, a, equal_var=False)
    return float(t), float(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=MAIN_CSV)
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--spread", type=float, default=25.0,
                    help="hypothese de spread pour les fichiers SANS colonne spread")
    ap.add_argument("--min-trades", type=int, default=200,
                    help="regle 6 de CLAUDE.md : pas de conclusion sous ~200 trades")
    ap.add_argument("--n-trials-cumule", type=int, default=2661,
                    help="compteur cumule de CLAUDE.md, ce test inclus")
    args = ap.parse_args()

    df = load_any(args.csv)
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]}")
    print(f"train <= {args.train_end} | TEST > {args.train_end}")
    print(f"sorties figees : k={K:g} fib_hi={FIB_HI:g} rr={RR:g} "
          f"fib_cap={SL_CAP_ATR:g} ATR time-stop={MAX_BARS} barres")
    print("UNE seule variable : le close doit-il etre dans la zone ?\n")

    resolus = {nom: resoudre(df, z, args.spread) for nom, z in CONFIGS}

    # --- 1. profondeur d'entree : l'ecart constate ------------------------
    print("=" * 78)
    print("=== 1. PROFONDEUR REELLE DE L'ENTREE (zone annoncee : 0,50 - 0,786) ===")
    print("=" * 78)
    for nom, res in resolus.items():
        d = res["fib_depth"]
        hors = float(((d < 0.50 - 1e-9) | (d > 0.786 + 1e-9)).mean())
        print(f"{nom}\n    n={len(res):5d}  min={d.min():.3f}  p05={d.quantile(.05):.3f}  "
              f"med={d.median():.3f}  p95={d.quantile(.95):.3f}  "
              f"hors zone={hors:.1%}  risque median={res['risk'].median():.2f} $")

    # --- 2. train, puis TEST ---------------------------------------------
    segments = {"train (regarde)": (None, args.train_end),
                "TEST (jamais consulte)": (args.train_end, None)}
    for seg, (lo, hi) in segments.items():
        print(f"\n{'=' * 78}\n=== 2. {seg.upper()} ===\n{'=' * 78}")
        lignes = [ligne(nom, res.loc[lo:hi]) for nom, res in resolus.items()]
        print(pd.DataFrame(lignes).to_string(index=False))
        a = resolus[CONFIGS[0][0]].loc[lo:hi]["R"]
        b = resolus[CONFIGS[1][0]].loc[lo:hi]["R"]
        t, p = ecart(a, b)
        signe = "+" if b.mean() > a.mean() else ""
        print(f"\n  ecart B - A : {signe}{b.mean() - a.mean():.4f} R  "
              f"(Welch t={t:+.2f}, p={p:.3f})")
        if min(len(a), len(b)) < args.min_trades:
            print(f"  /!\\ moins de {args.min_trades} trades : regle 6, aucune conclusion")

    # --- 3. decomposition : filtre ou decalage ? --------------------------
    print(f"\n{'=' * 78}\n=== 3. DECOMPOSITION — filtre ou decalage ? ===\n{'=' * 78}")
    a, b = resolus[CONFIGS[0][0]], resolus[CONFIGS[1][0]]
    ia, ib = set(a.index), set(b.index)
    communs = ia & ib
    print(f"  entrees de A : {len(a):5d}")
    print(f"  entrees de B : {len(b):5d}  dont {len(communs)} au meme horodatage "
          f"et {len(b) - len(communs)} DECALEES plus tard dans le meme setup")
    print(f"  setups de A abandonnes par B : {len(a) - len(communs)}")
    ecartes = a[~a.index.isin(list(ib))]
    gardes = a[a.index.isin(list(ib))]
    if len(ecartes) >= 30 and len(gardes) >= 30:
        print(f"\n  esperance des entrees de A que B ECARTE  : {ecartes['R'].mean():+.4f} R "
              f"(n={len(ecartes)}, profondeur med {ecartes['fib_depth'].median():.3f})")
        print(f"  esperance des entrees de A que B GARDE   : {gardes['R'].mean():+.4f} R "
              f"(n={len(gardes)}, profondeur med {gardes['fib_depth'].median():.3f})")
        t, p = ecart(ecartes["R"], gardes["R"])
        print(f"  ecart gardees - ecartees : {gardes['R'].mean() - ecartes['R'].mean():+.4f} R "
              f"(Welch t={t:+.2f}, p={p:.3f})")
        print("\n  Lecture : si B n'ecartait que des mauvais trades, la premiere ligne")
        print("  serait nettement plus basse que la seconde. C'est le seul endroit ou")
        print("  la comparaison est APPARIEE — ailleurs, B decale des entrees et")
        print("  produit des trades que A n'a jamais eus.")

    # --- 4. hors regime ---------------------------------------------------
    for path in OOS_CSV:
        try:
            d2 = load_any(path)
        except FileNotFoundError:
            print(f"\n(absent : {path})")
            continue
        print(f"\n{'=' * 78}\n=== 4. HORS REGIME : {path.split('/')[-1]}")
        print(f"    {len(d2):,} barres, {d2.index[0].date()} -> {d2.index[-1].date()}, "
              f"spread suppose = {args.spread:g} points, aucune reoptimisation")
        print("=" * 78)
        lignes = [ligne(nom, resoudre(d2, z, args.spread)) for nom, z in CONFIGS]
        print(pd.DataFrame(lignes).to_string(index=False))

    # --- 5. sanction statistique -----------------------------------------
    print(f"\n{'=' * 78}\n=== 5. SANCTION STATISTIQUE ===\n{'=' * 78}")
    R_test = resolus[CONFIGS[1][0]].loc[args.train_end:]["R"]
    R_ref = resolus[CONFIGS[0][0]].loc[args.train_end:]["R"]

    # Deux lectures, et il faut les deux.
    #
    # (a) LOCALE : la dispersion reellement observee entre les deux seules
    #     configurations comparees ici. C'est le handicap propre a CE test.
    # (b) CUMULEE : le compteur de CLAUDE.md. Faute de disposer des 2 660
    #     Sharpe precedents, on passe n_trials, ce qui est le repli DEGRADE
    #     documente dans deflated_sharpe — indicatif, pas une mesure.
    sr = [float(R.mean() / R.std()) if R.std() > 0 else 0.0 for R in (R_ref, R_test)]
    print(f"\n(a) deflation LOCALE (2 configurations comparees) :")
    for k, v in deflated_sharpe(R_test, sr_trials=np.array(sr)).items():
        print(f"      {k} = {v}")
    print(f"\n(b) deflation CUMULEE (n_trials={args.n_trials_cumule}, repli degrade) :")
    for k, v in deflated_sharpe(R_test, n_trials=args.n_trials_cumule).items():
        print(f"      {k} = {v}")

    print("\nOn ne conclut a un avantage que si dsr > 0,95 — et il faut que les DEUX")
    print("lectures tiennent, pas seulement la locale.")
    print(f"\nCompteur d'essais : +1 configuration. A porter a "
          f"{args.n_trials_cumule} dans CLAUDE.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
