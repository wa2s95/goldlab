#!/usr/bin/env python3
"""Probabilite de hausse/baisse de XAUUSD, et ce qu'elle vaut reellement.

Repond a deux demandes :

  1. « quelles sont les donnees pertinentes ? »  -> classement des features
     par importance, mesure sur des plis hors echantillon.
  2. « quel pourcentage de chance que ca monte ou descende ? » -> une
     probabilite calibree, ACCOMPAGNEE de sa mesure de fiabilite.

Le point 2 sans sa mesure serait trompeur : n'importe quel modele produit un
pourcentage, y compris un modele qui ne sait rien. La question utile n'est pas
« quel est le chiffre ? » mais « ce chiffre bat-il le taux de base, est-il
calibre, et depasse-t-il le seuil de rentabilite ? ». Les trois sont imprimes.

Usage :
    python predict_direction.py --horizon 32
    python predict_direction.py --horizon 8 --band-atr 0.5
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from goldlab.proba import (brier_skill_score, edge_requis, reliability_table,
                           walk_forward_proba)
from goldlab.research import MAIN_CSV, OOS_CSV, load_any

pd.set_option("display.width", 160)


def section(t: str) -> None:
    print(f"\n{'=' * 84}\n{t}\n{'=' * 84}")


def rapport(res: pd.DataFrame, horizon: int, label: str) -> dict:
    y = res["y"].to_numpy()
    section(f"{label} — horizon {horizon} barres ({horizon * 15 / 60:g} h), "
            f"{len(res)} echantillons DISJOINTS hors echantillon")

    brut = brier_skill_score(y, res["p_brut"].to_numpy())
    cal = brier_skill_score(y, res["p_calibre"].to_numpy())
    print(f"  taux de base (part de hausses)      : {brut['taux_de_base']:.2%}")
    print(f"  Brier brut / calibre                : {brut['brier']:.5f} / {cal['brier']:.5f}")
    print(f"  Brier de reference (taux de base)   : {brut['brier_reference']:.5f}")
    print(f"  Brier Skill Score brut / calibre    : {brut['bss']:+.5f} / {cal['bss']:+.5f}")
    print()
    print("  BSS <= 0 : le modele n'apporte rien de plus que d'annoncer le taux")
    print("  de base en permanence — le pourcentage produit est alors decoratif.")

    print("\n  --- table de fiabilite (probabilite calibree) ---")
    tab = reliability_table(y, res["p_calibre"].to_numpy())
    print("  " + (tab.to_string(index=False).replace("\n", "\n  ")
                  if len(tab) else "aucune tranche assez peuplee"))

    p = res["p_calibre"].to_numpy()
    print(f"\n  amplitude des probabilites : min={p.min():.3f}  "
          f"median={np.median(p):.3f}  max={p.max():.3f}")
    print(f"  ecart-type                 : {p.std():.4f}")
    print("  Un modele sans information produit une probabilite quasi constante,")
    print("  collee au taux de base : c'est l'ecart-type qui le revele.")
    return cal


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=MAIN_CSV)
    ap.add_argument("--oos-csv", nargs="*", default=OOS_CSV)
    ap.add_argument("--horizon", type=int, default=32,
                    help="horizon de prediction en barres M15 (32 = 8 h)")
    ap.add_argument("--band-atr", type=float, default=0.0,
                    help="zone morte en ATR ; 0 = direction brute")
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--model", default="lgb", choices=["lgb", "lin"])
    ap.add_argument("--top-features", type=int, default=15)
    args = ap.parse_args()

    df = load_any(args.csv)
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]}")

    res, imp = walk_forward_proba(df, horizon=args.horizon, band_atr=args.band_atr,
                                  n_folds=args.folds, model=args.model)
    cal = rapport(res, args.horizon, "XAUUSD 2022-2026")

    section("DONNEES PERTINENTES — importance des features")
    print("Moyenne des gains de split LightGBM sur les plis d'entrainement.")
    print("A lire comme « ce que le modele regarde », PAS comme « ce qui predit ».")
    print("Une feature peut dominer le classement dans un modele sans pouvoir")
    print("predictif reel — c'est le BSS ci-dessus qui tranche, pas ce tableau.\n")
    print(imp.head(args.top_features).to_string(index=False))

    section("SEUIL DE RENTABILITE")
    e = edge_requis()
    print(f"  cout aller-retour supposé  : {e['cout_points']:g} points "
          f"(spread median 6 + slippage 8)")
    print(f"  mouvement de reference     : {e['mouvement_points']:g} points "
          f"(ATR(14) median M15 = 2.90 $)")
    print(f"  probabilite minimale       : {e['proba_minimale']:.2%}")
    print(f"  soit un avantage de        : {e['edge_minimal_pct']:+.3f} point de %"
          " au-dessus de 50 %")
    p = res["p_calibre"].to_numpy()
    marge = e["proba_minimale"] - 0.5
    base = float(res["y"].mean())
    print(f"\n  part des barres au-dessus du seuil, mesuree depuis 50 %   : "
          f"{float((np.abs(p - 0.5) > marge).mean()):.1%}")
    print(f"  part des barres au-dessus du seuil, mesuree depuis {base:.1%} : "
          f"{float((np.abs(p - base) > marge).mean()):.1%}")
    print()
    print(f"  ATTENTION a la premiere ligne. Sur ce segment l'or monte {base:.1%} du")
    print(f"  temps : annoncer « hausse » systematiquement franchit deja le seuil de")
    print(f"  {e['proba_minimale']:.2%} sans aucune competence. C'est la DERIVE du marche")
    print("  haussier 2022-2026, pas une prediction — et elle ne se rejoue pas.")
    print("  La seconde ligne mesure l'ecart au taux de base, c'est-a-dire ce que le")
    print("  modele ajoute reellement. C'est celle qui compte.")

    # --- confirmation sur d'autres regimes ---------------------------------
    for path in args.oos_csv:
        try:
            d2 = load_any(path)
        except FileNotFoundError:
            continue
        try:
            # min_train plus bas : le segment 2021 ne fait que 15 mois, donc
            # ~940 echantillons disjoints a l'horizon 8 h. Le seuil de
            # production (500, soit 1000 requis) l'ecarterait silencieusement
            # du rapport — or c'est justement un regime de validation.
            r2, _ = walk_forward_proba(d2, horizon=args.horizon,
                                       band_atr=args.band_atr,
                                       n_folds=args.folds, model=args.model,
                                       min_train=300)
        except ValueError as exc:
            print(f"\n({path} ignore : {exc})")
            continue
        rapport(r2, args.horizon, f"AUTRE REGIME — {path.split('/')[-1]}")

    section("LECTURE")
    if cal["bss"] <= 0:
        print("Le Brier Skill Score est nul ou negatif sur le segment principal :")
        print("le modele ne bat pas la simple annonce du taux de base. Le")
        print("pourcentage affiche n'est alors PAS exploitable, et aucun reglage")
        print("de seuil ne le rendra exploitable — il n'y a pas d'information a")
        print("seuiller. (Regle 5 de CLAUDE.md : signaler les resultats negatifs.)")
    else:
        print("Le BSS est positif : le modele apporte de l'information. Verifier")
        print("maintenant (a) qu'il reste positif sur les autres regimes,")
        print("(b) que la table de fiabilite est proche de la diagonale, et")
        print("(c) que l'avantage depasse le seuil de rentabilite ci-dessus —")
        print("un BSS positif mais sous le seuil de couts ne se trade pas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
