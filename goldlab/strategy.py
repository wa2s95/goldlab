"""Strategie de base : retracement de Fibonacci sur impulsion.

impulsion -> une bougie dont la MECHE touche la zone [fib_lo ; fib_hi] du
retracement -> si cette bougie cloture dans le sens de l'impulsion, entree a
son CLOSE. SL au 78.6 % (plafonne selon exit_model), TP a rr x R.

ATTENTION a la formulation, elle a ete fausse longtemps. Cet en-tete disait
« retracement en zone 50-61.8 % -> entree », ce qui laisse croire que l'entree
se fait DANS la zone. C'est faux : le contact est teste sur la meche
(`low <= z_hi`) et l'entree se fait au close — or la bougie de confirmation
est haussiere par construction, donc son close est en haut de la bougie.
Mesure sur XAUUSD M15 2022-2026, config de production : la profondeur mediane
d'entree vaut 0.479 et **58 % des entrees sont moins profondes que 0.50**,
jusqu'a 0.015 (entree collee au sommet de l'impulsion).

Ce n'est PAS un defaut a corriger : exiger le close dans la zone a ete mesure
et degrade l'esperance sur les quatre segments (voir `ENTREE_ZONE.md` et
l'option `entry_in_zone` plus bas). C'est la description qui etait fausse, pas
le comportement.

Le detecteur de swing est un ZigZag base ATR **causal** : un pivot n'est
declare qu'au moment ou le prix s'est retourne de k*ATR, donc son indice de
confirmation est toujours posterieur a l'indice du pivot lui-meme. Aucun
signal n'utilise un pivot avant sa confirmation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr, momentum_confirmation


def zigzag_pivots(df: pd.DataFrame, k: float = 2.0, atr_n: int = 14) -> list[dict]:
    """Retourne les pivots [{i, i_confirm, price, kind}] ('H' ou 'L')."""
    a = atr(df, atr_n).to_numpy()
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)

    pivots: list[dict] = []
    direction = 0          # +1 = on cherche un high, -1 = on cherche un low
    ext_i, ext_p = 0, high[0]

    for i in range(atr_n + 1, n):
        thr = k * a[i]
        if not np.isfinite(thr) or thr <= 0:
            continue

        if direction >= 0:
            if high[i] > ext_p:
                ext_i, ext_p = i, high[i]
            elif ext_p - low[i] > thr:
                # `ext_i > 0` n'est pas un detail. L'extremum est AMORCE a
                # high[0], qui n'est pas un swing mais le bord de la fenetre :
                # sa valeur change avec le point de depart de l'historique
                # (1950.74 / 1950.22 / 1949.84 selon qu'on demarre a 0, 1 ou 2).
                # L'emettre comme pivot fabriquerait une impulsion mesuree
                # depuis un prix arbitraire, donc une zone de Fibonacci et un
                # stop arbitraires eux aussi. Des qu'un vrai maximum a ete
                # rencontre depuis le demarrage (ext_i > 0), le pivot est
                # legitime et il est emis normalement.
                #
                # Les deux branches de ce test etaient identiques : l'intention
                # etait ecrite, elle n'etait pas appliquee.
                if ext_i > 0:
                    pivots.append({"i": ext_i, "i_confirm": i, "price": ext_p, "kind": "H"})
                direction = -1
                ext_i, ext_p = i, low[i]
        else:
            if low[i] < ext_p:
                ext_i, ext_p = i, low[i]
            elif high[i] - ext_p > thr:
                pivots.append({"i": ext_i, "i_confirm": i, "price": ext_p, "kind": "L"})
                direction = 1
                ext_i, ext_p = i, high[i]

    return pivots


def generate_signals(df: pd.DataFrame, k: float = 2.0,
                     fib_lo: float = 0.50, fib_hi: float = 0.618,
                     fib_stop: float = 0.786, rr: float = 2.0,
                     max_wait: int = 96, min_leg_atr: float = 3.0,
                     exit_model: str = "fib", sl_atr: float = 1.0,
                     sl_cap_atr: float = 2.0, atr_n: int = 14,
                     entry_in_zone: bool = False,
                     confirm: str = "none", confirm_wait: bool = True, rsi_n: int = 14,
                     rsi_band: float = 70.0, macd_mode: str = "slope",
                     macd_fast: int = 12, macd_slow: int = 26,
                     macd_signal: int = 9) -> pd.DataFrame:
    """Genere les evenements de trade de la strategie de base.

    `exit_model` ne change QUE le placement des barrieres, jamais la decision
    d'entrer ni son sens :

    - "fib" (defaut) : SL au retracement 78.6 % de l'impulsion, TP a rr x R.
      La distance de stop est donc proportionnelle a la LONGUEUR DE LA JAMBE,
      qui vaut au minimum min_leg_atr x ATR et souvent bien plus. Sur XAUUSD
      M15 cela donne un risque median de ~1.9 ATR et un TP a ~5.8 ATR : hors
      d'echelle pour du scalping, plusieurs heures a plusieurs jours de
      detention.

    - "atr" : SL = sl_atr x ATR(atr_n) a partir du prix d'entree, TP = rr x SL.
      La distance ne depend plus de la geometrie du swing mais de la
      volatilite courante, donc reste stable quand la jambe est longue.

    - "fib_cap" : stop Fibonacci, mais rapproche s'il depasse sl_cap_atr x ATR.
      Compromis : la geometrie du setup est conservee sur les trades normaux
      et seule la queue de distribution est coupee. C'est cette queue (top
      quintile a plus de 2.5 ATR) qui produit les detentions de 11 h a
      plusieurs jours.

    Dans les trois cas le niveau Fibonacci 78.6 % continue de servir
    d'INVALIDATION avant l'entree (on abandonne le setup si le prix le casse
    pendant l'attente) : c'est de la logique de decision, pas de la sortie.

    `entry_in_zone` corrige un ECART MESURE entre ce que decrit l'en-tete de ce
    module et ce que fait le code. Le contact avec la zone est teste sur la
    MECHE (`low <= z_hi`), alors que l'entree se fait au CLOSE — et la bougie de
    confirmation etant haussiere, son close est en haut de la bougie. Sur
    XAUUSD M15 2022-2026, config de production (k=3, fib_hi=0.786, rr=3) :

        profondeur reelle de l'entree (fib_depth), zone annoncee [0.50 ; 0.786]
        min 0.015 | p05 0.305 | mediane 0.479 | p95 0.648 | max 0.755
        58 % des entrees sont MOINS profondes que 0.50 (0 % plus profondes)

    Le risque vaut (0.786 - profondeur) x jambe, donc une entree a 0.015 risque
    0.771 x jambe la ou la mediane risque 0.307 — 2,5 fois plus. On pouvait en
    deduire que c'etait la vraie source de la queue de distribution que
    SCALPING.md §2 attribue a la longueur de la jambe. C'ETAIT FAUX, et la
    mesure ci-dessous dit pourquoi.

    - False (DEFAUT) : comportement historique, inchange. Une mèche qui pique
      la zone et remonte suffit.
    - True : le CLOSE doit lui aussi tomber dans [50 % ; fib_hi]. Sinon on
      continue d'attendre dans la zone (on n'abandonne pas le setup).

    MESURE, et le resultat est NEGATIF (`ENTREE_ZONE.md`, compteur d'essais
    2661). L'esperance se degrade sur les quatre segments :

        segment        A. reference        B. entry_in_zone
        train          +0.0518 (n=1392)    -0.0258 (n=961)
        TEST           +0.0868 (n=987)     +0.0582 (n=695)
        2013-2020      -0.1385 (n=5205)    -0.2138 (n=3230)
        2021           -0.1385 (n=824)     -0.1689 (n=511)

    La raison est arithmetique et j'avais predit l'inverse : le cout (spread +
    slippage) est fixe EN DOLLARS, pas en fraction du risque. Entrer plus
    profond reduit le risque (5.85 $ -> 4.51 $) donc AUGMENTE le cout/risque
    (0.027 -> 0.035). C'est exactement la relation monotone de SCALPING.md §4,
    atteinte par une porte differente.

    Et le point decisif : les entrees « hors zone » ne sont pas de mauvais
    trades. Leur esperance (+0.0636 R, n=1387) est indiscernable de celle des
    entrees dans la zone (+0.0684 R, n=990) — ecart +0.005 R, p = 0.94. Le stop
    plus large est compense par un TP proportionnellement plus lointain, c'est
    le propre d'une mesure en R.

    Le defaut reste donc False, et il n'y a plus de raison de basculer.

    `confirm` ajoute un SECOND AVIS d'elan a la bougie de confirmation (voir
    features.momentum_confirmation) : "rsi", "macd", "both", ou "none" pour le
    comportement historique. La condition s'ajoute a la bougie de
    confirmation, elle ne la remplace pas.

    `confirm_wait` decide de ce qu'on fait quand la bougie de confirmation se
    presente SANS l'elan :

    - True (defaut) : on continue d'attendre dans la zone. Le setup entre plus
      tard, ou pas du tout — c'est un DECALAGE d'entree bien plus qu'un
      filtre.
    - False : on abandonne le setup. C'est un vrai filtre, beaucoup plus
      selectif, au prix de trades manques.

    Les deux sont mesures separement : ils repondent a deux questions
    differentes ("entrer mieux" contre "entrer moins"), et rien ne garantit
    a priori qu'ils aillent dans le meme sens.
    """
    if exit_model not in ("fib", "atr", "fib_cap"):
        raise ValueError(
            f"exit_model inconnu : {exit_model!r} (attendu 'fib', 'atr' ou 'fib_cap')")

    a = atr(df, atr_n).to_numpy()
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    idx = df.index

    long_ok, short_ok = momentum_confirmation(
        df, mode=confirm, rsi_n=rsi_n, rsi_band=rsi_band, macd_mode=macd_mode,
        macd_fast=macd_fast, macd_slow=macd_slow, macd_signal=macd_signal)

    pivots = zigzag_pivots(df, k=k)
    events = []

    for p in range(1, len(pivots)):
        p0, p1 = pivots[p - 1], pivots[p]
        leg = abs(p1["price"] - p0["price"])
        if not np.isfinite(a[p1["i_confirm"]]) or leg < min_leg_atr * a[p1["i_confirm"]]:
            continue

        long = p1["kind"] == "H"      # impulsion haussiere -> on cherche un achat
        if long:
            z_hi = p1["price"] - fib_lo * leg
            z_lo = p1["price"] - fib_hi * leg
            stop = p1["price"] - fib_stop * leg
        else:
            z_lo = p1["price"] + fib_lo * leg
            z_hi = p1["price"] + fib_hi * leg
            stop = p1["price"] + fib_stop * leg

        start = p1["i_confirm"] + 1
        # `len(df)` et non `len(df) - 1` : la boucle ne lit que des donnees de
        # la barre i (o/h/l/c/atr), jamais i+1, donc la DERNIERE barre close est
        # une barre de decision legitime. L'exclure paraissait prudent ; en
        # realite elle rendait le bot muet en production, ou l'unique barre
        # candidate a chaque reveil est justement la derniere
        # (live.run_iteration ne retient que `ev.index == last_closed`).
        end = min(start + max_wait, len(df))
        touched = False

        for i in range(start, end):
            in_zone = (l[i] <= z_hi and h[i] >= z_lo)
            if in_zone:
                touched = True
            if not touched:
                continue
            # invalidation : le prix casse le niveau de stop avant l'entree
            if (long and l[i] < stop) or (not long and h[i] > stop):
                break
            # bougie de confirmation dans le sens de l'impulsion...
            candle = (c[i] > o[i]) if long else (c[i] < o[i])
            # ... plus le second avis d'elan (RSI / MACD) si `confirm` le demande.
            elan = long_ok[i] if long else short_ok[i]
            if in_zone and candle and not elan and not confirm_wait:
                break                      # mode filtre : setup abandonne
            confirmed = candle and elan
            # `entry_in_zone` : le close doit lui aussi etre dans la zone, pas
            # seulement la meche (voir docstring). z_lo <= z_hi dans les deux
            # sens, l'intervalle est numerique.
            close_ok = (z_lo <= c[i] <= z_hi) if entry_in_zone else True
            if in_zone and confirmed and close_ok:
                entry = c[i]
                fib_risk = abs(entry - stop)
                # garde-fou de setup degenere : entree collee au 78.6 %. Il
                # reste base sur la geometrie meme en mode ATR, car c'est un
                # critere de QUALITE DU SIGNAL, pas de dimensionnement.
                if fib_risk <= 0 or fib_risk < 0.2 * a[i]:
                    break

                if exit_model == "atr":
                    risk = sl_atr * a[i]
                    sl = entry - risk if long else entry + risk
                elif exit_model == "fib_cap":
                    risk = min(fib_risk, sl_cap_atr * a[i])
                    sl = entry - risk if long else entry + risk
                else:
                    risk, sl = fib_risk, stop
                if not np.isfinite(risk) or risk <= 0:
                    break

                tp = entry + rr * risk if long else entry - rr * risk
                events.append({
                    "t_entry": idx[i], "i_entry": i, "side": 1 if long else -1,
                    "entry": entry, "sl": sl, "tp": tp,
                    "risk": risk, "leg_atr": leg / a[i],
                    "fib_depth": abs(p1["price"] - entry) / leg,
                    "atr_entry": a[i],
                })
                break

    ev = pd.DataFrame(events)
    if ev.empty:
        return ev
    return ev.set_index("t_entry").sort_index()
