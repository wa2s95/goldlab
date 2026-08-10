#!/usr/bin/env python3
"""Comparaison de familles de strategies d'ENTREE sur XAUUSD.

Fonctionne en M15, H1 et H4 via --timeframe (les donnees M15 sont reagregees)
et sur les 13,6 ans reunis via --combine.

Question posee. `RESULTATS.md` rejette l'hypothese Fibonacci sur 12,3 ans.
Restait une ambiguite : l'echec vient-il de CETTE strategie, ou l'or M15
est-il simplement inexploitable a ce niveau de couts ? On ne peut pas
repondre avec une seule famille de signaux. Ce script en met quatre en
concurrence sur exactement la meme machinerie.

Les quatre familles sont choisies pour etre structurellement DIFFERENTES,
pas pour couvrir un catalogue :

  - `donchian`    : achete l'extension (suivi de tendance)
  - `meanrev`     : achete le retour a la moyenne (contre-tendance)
  - `ma_pullback` : achete le repli dans la tendance (structure, sans ZigZag)
  - `fib`         : la strategie historique, comme REFERENCE a battre

Si les quatre echouent, la conclusion ne porte plus sur une strategie mais
sur l'actif et le niveau de couts — et c'est une reponse bien plus utile.

Protocole (regle 4 de CLAUDE.md : aucun reglage choisi sur l'ensemble des
donnees) :

  - la grille est balayee et le gagnant choisi UNIQUEMENT sur TRAIN
    (2022-04 -> 2024-10) ;
  - chaque gagnant est ensuite FIGE et mesure sur TEST (2024-11 -> 2026-07),
    jamais consulte pendant le choix, puis sur deux regimes entierement
    differents (2013-2020, 2021) ;
  - le nombre de configurations est compte et injecte dans le Deflated Sharpe
    Ratio, avec la dispersion reelle des essais.

Usage :
    python research_entries.py                    # balayage complet
    python research_entries.py --strategies donchian meanrev
"""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np
import pandas as pd

from goldlab.backtest import deflated_sharpe
from goldlab.data import TIMEFRAMES, resample_ohlc
from goldlab.research import (MAIN_CSV, OOS_CSV, TRAIN_END, apply_barriers,
                              load_any, load_combined, resolve_fast, summarize)
from goldlab.strategies import REGISTRY, get_strategy

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


# --------------------------------------------------------------------------
# Grilles d'ENTREE, une par famille.
#
# Elles sont deliberement PETITES. Chaque configuration essayee est payee
# definitivement en puissance statistique (elle augmente le seuil de hasard du
# DSR), donc balayer large n'est pas gratuit : c'est le moyen le plus sur de
# trouver un faux avantage. Chaque valeur ci-dessous correspond a une question
# precise, pas a un quadrillage.
# --------------------------------------------------------------------------
ENTRY_GRIDS: dict[str, list[dict]] = {
    # n = horizon du canal : 24 barres = 6 h, 96 = un jour de bourse.
    # min_adx : le breakout doit-il exiger une tendance deja etablie ?
    "donchian": [{"n": n, "min_adx": adx}
                 for n, adx in itertools.product([24, 48, 96], [0.0, 20.0])],

    # z_entry : a partir de quel exces on fade. max_adx : le filtre de regime
    # (25 = on refuse d'operer en tendance marquee, ou cette famille meurt).
    "meanrev": [{"n": n, "z_entry": z, "max_adx": adx}
                for n, z, adx in itertools.product([48, 96], [2.0, 2.5], [100.0, 25.0])],

    "ma_pullback": [{"fast": f, "slow": s}
                    for f, s in itertools.product([20, 50], [100, 200])],

    # Reference : les parametres retenus dans SCALPING.md §5, pas un balayage.
    "fib": [{"k": 3.0, "fib_hi": 0.786}],
}

# Grille de SORTIE, commune a toutes les familles pour que la comparaison soit
# equitable. Les valeurs viennent des conclusions de SCALPING.md : les stops
# tres serres y sont refutes, inutile de les reessayer.
EXIT_GRID = (
    [{"model": "fib_cap", "sl_cap_atr": c, "sl_atr": np.nan} for c in (1.5, 3.0)]
    + [{"model": "atr", "sl_atr": 1.0, "sl_cap_atr": np.nan}]
)
RRS = (1.5, 2.0, 3.0)

# Le time-stop est exprime en HEURES, pas en barres : c'est la seule facon de
# comparer equitablement M15, H1 et H4. « 32 barres » ne veut rien dire d'une
# echelle a l'autre ; « 8 h » veut dire la meme chose partout.
MAX_HOLD_HOURS = (8, 24)


def max_bars_for(bar_minutes: int) -> tuple[int, ...]:
    return tuple(max(1, int(h * 60 / bar_minutes)) for h in MAX_HOLD_HOURS)


# Les parametres d'ENTREE sont stockes prefixes (`p_n`, `p_min_adx`...) et non
# a plat. Sans prefixe, le `n` de `donchian` (longueur du canal) entre en
# collision avec le `n` de `summarize` (nombre de trades) : le second ecrase le
# premier et les configurations relues pour l'evaluation hors echantillon ne
# sont plus celles choisies sur le train. Le bug est silencieux — il produit
# des resultats parfaitement plausibles pour une configuration qui n'a jamais
# ete selectionnee.
P = "p_"


def entry_params(row: dict) -> dict:
    """Reconstitue les parametres d'entree depuis une ligne de la grille.

    Le retour a `int` n'est pas cosmetique. Des que la grille melange des
    familles qui n'ont pas les memes parametres, les cases absentes valent NaN
    et pandas promeut la colonne en float64 : `p_n` revient a 96.0, que
    `rolling()` refuse. Le bug ne se declenche donc QUE sur un balayage
    multi-familles — d'ou l'importance que le test couvre le registre complet
    et pas deux familles qui partagent leurs parametres.
    """
    out = {}
    for k, v in row.items():
        if not k.startswith(P) or pd.isna(v):
            continue
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            v = int(v)
        out[k[len(P):]] = v
    return out


def entry_label(name: str, params: dict) -> str:
    return f"{name}(" + ", ".join(f"{k}={v:g}" for k, v in params.items()) + ")"


def exit_label(cfg: dict, bar_minutes: int = 15) -> str:
    if cfg["model"] == "atr":
        d = f"SL={cfg['sl_atr']:g} ATR"
    elif cfg["model"] == "fib_cap":
        d = f"SL=geo plafonne {cfg['sl_cap_atr']:g} ATR"
    else:
        d = "SL=geo"
    return (f"{d}, TP={cfg['rr']:g} R, time-stop={int(cfg['max_bars'])} barres "
            f"({int(cfg['max_bars']) * bar_minutes / 60:g} h)")


def full_label(row: dict, bar_minutes: int = 15) -> str:
    return (f"{entry_label(row['strategy'], entry_params(row))} | "
            f"{exit_label(row, bar_minutes)}")


# --------------------------------------------------------------------------
def sweep(df: pd.DataFrame, names: list[str], train_end: str,
          spread: float, verbose: bool = True,
          max_barss: tuple[int, ...] = (32, 96)) -> pd.DataFrame:
    """Balaye toutes les familles. Les metriques renvoyees sont celles du TRAIN."""
    rows = []
    for name in names:
        strat = get_strategy(name)
        grid = ENTRY_GRIDS[name]
        for params in grid:
            # Les entrees ne dependent pas des parametres de sortie (garanti par
            # tests/test_strategies.py) : on les genere une seule fois.
            base = strat(df, exit_model="fib", **params)
            if base.empty or len(base) < 50:
                if verbose:
                    print(f"  {entry_label(name, params):<42} -> {len(base)} signaux, ignore")
                continue
            annees = (df.index[-1] - df.index[0]).days / 365.25
            if verbose:
                print(f"  {entry_label(name, params):<42} -> {len(base):5d} signaux "
                      f"({len(base) / annees:4.0f}/an)")

            for ex, rr, mb in itertools.product(EXIT_GRID, RRS, max_barss):
                ev = apply_barriers(base, ex["model"], rr,
                                    sl_atr=ex["sl_atr"], sl_cap_atr=ex["sl_cap_atr"])
                full = resolve_fast(df, ev, max_bars=mb, spread_points=spread)
                s = summarize(full.loc[:train_end])
                if "exp_R" not in s:
                    continue
                R = full.loc[:train_end, "R"]
                rows.append({
                    "strategy": name,
                    **{P + k: v for k, v in params.items()},
                    **ex, "rr": rr, "max_bars": mb,
                    "sr_trade": float(R.mean() / R.std(ddof=1)) if R.std(ddof=1) > 0 else 0.0,
                    **s,
                })
    return pd.DataFrame(rows)


def evaluate(df: pd.DataFrame, row: dict, spread: float,
             segments: dict[str, tuple[str | None, str | None]]) -> pd.DataFrame:
    """Applique UNE configuration figee et rend les metriques par segment."""
    params = entry_params(row)
    base = get_strategy(row["strategy"])(df, exit_model="fib", **params)
    if base.empty:
        return pd.DataFrame([{"segment": n, "n": 0} for n in segments])
    ev = apply_barriers(base, row["model"], row["rr"],
                        sl_atr=row["sl_atr"], sl_cap_atr=row["sl_cap_atr"])
    full = resolve_fast(df, ev, max_bars=int(row["max_bars"]), spread_points=spread)
    return pd.DataFrame([{"segment": n, **summarize(full.loc[lo:hi])}
                         for n, (lo, hi) in segments.items()])


def r_series(df: pd.DataFrame, row: dict, spread: float,
             lo=None, hi=None) -> pd.Series:
    params = entry_params(row)
    base = get_strategy(row["strategy"])(df, exit_model="fib", **params)
    if base.empty:
        return pd.Series(dtype=float)
    ev = apply_barriers(base, row["model"], row["rr"],
                        sl_atr=row["sl_atr"], sl_cap_atr=row["sl_cap_atr"])
    full = resolve_fast(df, ev, max_bars=int(row["max_bars"]), spread_points=spread)
    return full.loc[lo:hi, "R"]


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=MAIN_CSV)
    ap.add_argument("--oos-csv", nargs="*", default=OOS_CSV)
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--spread", type=float, default=25.0)
    ap.add_argument("--strategies", nargs="*", default=sorted(ENTRY_GRIDS))
    ap.add_argument("--min-trades", type=int, default=200,
                    help="regle 6 de CLAUDE.md : pas de conclusion sous ~200 trades")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--timeframe", default="M15", choices=sorted(TIMEFRAMES),
                    help="echelle de temps ; les donnees M15 sont reagregees")
    ap.add_argument("--trials-deja", type=int, default=997,
                    help="configurations deja comptees avant ce balayage "
                         "(voir le compteur de CLAUDE.md)")
    ap.add_argument("--combine", action="store_true",
                    help="reunit 2013-2026 en une serie continue a spread uniforme ; "
                         "indispensable en H4, ou chaque fichier isole donne trop "
                         "peu de trades pour conclure (regle 6 de CLAUDE.md)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = f"research_entries_{args.timeframe}.csv"

    unknown = [s for s in args.strategies if s not in ENTRY_GRIDS]
    if unknown:
        print(f"strategies inconnues : {unknown} (dispo : {sorted(ENTRY_GRIDS)})")
        return 1

    bar_min = TIMEFRAMES[args.timeframe]
    max_barss = max_bars_for(bar_min)

    df = load_combined() if args.combine else load_any(args.csv)
    if args.combine:
        print(f"jeux reunis 2013-2026, spread uniforme = {args.spread:g} points "
              f"(le confondant de spread est elimine par construction)")
    if args.timeframe != "M15":
        avant = len(df)
        df = resample_ohlc(df, args.timeframe)
        print(f"reagrege M15 -> {args.timeframe} : {avant:,} -> {len(df):,} barres")
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]}")
    print(f"train <= {args.train_end} | TEST > {args.train_end}")
    print(f"time-stop teste : {max_barss} barres = "
          f"{tuple(int(b * bar_min / 60) for b in max_barss)} h\n")

    print("=== BALAYAGE (metriques du segment TRAIN uniquement) ===")
    grid = sweep(df, args.strategies, args.train_end, args.spread,
                 max_barss=max_barss)
    if grid.empty:
        print("aucune configuration exploitable."); return 1
    n_trials = len(grid)
    print(f"\n{n_trials} configurations evaluees sur le train.")

    grid.to_csv(args.out, index=False)
    print(f"(grille complete ecrite dans {args.out})")

    eligible = grid[grid["n"] >= args.min_trades]
    if eligible.empty:
        print(f"\naucune config n'atteint {args.min_trades} trades sur le train.")
        return 1

    # les colonnes p_* rendent la config d'ENTREE lisible dans le tableau ;
    # sans elles on ne sait pas quelle variante de la famille a gagne.
    pcols = [c for c in grid.columns if c.startswith(P)]
    show = (["strategy"] + pcols + ["model", "sl_atr", "sl_cap_atr", "rr", "max_bars",
             "n", "exp_R", "t", "win_%", "hold_med_bars", "hold_p90",
             "timeout_%", "cost/risk"])

    print(f"\n--- top {args.top} toutes familles confondues, sur TRAIN ---")
    print(eligible.sort_values("exp_R", ascending=False).head(args.top)[show]
          .to_string(index=False))
    print("\n--- les 5 pires, pour situer l'echelle ---")
    print(eligible.sort_values("exp_R").head(5)[show].to_string(index=False))

    # --- meilleur de CHAQUE famille, choisi sur train, puis fige --------------
    best_par_famille = []
    for name in args.strategies:
        sub = eligible[eligible["strategy"] == name]
        if sub.empty:
            print(f"\n[{name}] aucune config au-dessus de {args.min_trades} trades.")
            continue
        best_par_famille.append(sub.sort_values("exp_R", ascending=False).iloc[0].to_dict())

    segments = {
        "train (a servi au choix)": (None, args.train_end),
        "TEST (jamais regarde)": (args.train_end, None),
    }

    print(f"\n{'=' * 100}\n=== CONFIGS FIGEES SUR TRAIN, MESUREES AILLEURS ===\n{'=' * 100}")
    for row in best_par_famille:
        print(f"\n--- {full_label(row, bar_min)} ---")
        print(evaluate(df, row, args.spread, segments).to_string(index=False))

    # --- regimes hors echantillon -------------------------------------------
    oos_frames = {}
    for path in args.oos_csv:
        try:
            d = load_any(path)
            oos_frames[path.split("/")[-1]] = (
                d if args.timeframe == "M15" else resample_ohlc(d, args.timeframe))
        except FileNotFoundError:
            print(f"\n(absent : {path})")

    for nom, d2 in oos_frames.items():
        print(f"\n{'=' * 100}\n=== HORS REGIME : {nom} "
              f"({len(d2):,} barres, {d2.index[0].date()} -> {d2.index[-1].date()})\n"
              f"    spread suppose = {args.spread:g} points, AUCUNE reoptimisation\n{'=' * 100}")
        for row in best_par_famille:
            res = evaluate(d2, row, args.spread, {"tout": (None, None)}).iloc[0]
            if "exp_R" not in res or pd.isna(res.get("exp_R")):
                print(f"  {row['strategy']:<14} n={int(res['n']):5d} — trop peu de trades")
                continue
            print(f"  {row['strategy']:<14} exp={res['exp_R']:+.4f}  t={res['t']:+6.2f}  "
                  f"n={int(res['n']):5d}  win={res['win_%']:4.1f}%  "
                  f"hold_p90={int(res['hold_p90']):3d}  cost/risk={res['cost/risk']:.3f}")

    # --- verdict statistique -------------------------------------------------
    print(f"\n{'=' * 100}\n=== VERDICT STATISTIQUE (sur TEST, jamais utilise pour choisir) ===\n"
          f"{'=' * 100}")
    print("Le DSR utilise la dispersion reelle des "
          f"{n_trials} essais. Il repond a : « sachant que j'ai\n"
          "essaye tout ca, quelle est la probabilite que cet avantage soit reel ? »\n"
          "Seuil de conclusion : dsr > 0.95.\n")
    sr_trials = grid["sr_trade"].to_numpy()
    for row in best_par_famille:
        R = r_series(df, row, args.spread, lo=args.train_end)
        if len(R) < 30:
            print(f"  {row['strategy']:<14} : trop peu de trades sur TEST.")
            continue
        d = deflated_sharpe(R, sr_trials=sr_trials)
        print(f"  {row['strategy']:<14} n={d['n']:5d}  SR/trade={d['sharpe_par_trade']:+.4f}  "
              f"seuil_hasard={d['seuil_hasard_SR0']:.4f}  dsr={d['dsr']:.3f}  "
              f"{'SIGNIFICATIF' if d['significatif_5pct'] else '— non significatif'}")

    print(f"\n{'=' * 100}")
    print(f"n_trials de ce balayage : {n_trials}. Cumule avec les "
          f"{args.trials_deja} deja comptees : {n_trials + args.trials_deja}.")
    print("Reporter cette valeur dans CLAUDE.md. Chaque echelle de temps balayee "
          "compte pour elle-meme : un balayage")
    print("H4 n'annule pas le cout statistique du balayage M15, il s'y ajoute.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
