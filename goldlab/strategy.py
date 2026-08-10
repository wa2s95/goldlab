"""Strategie de base : retracement de Fibonacci sur impulsion.

tendance -> impulsion -> retracement en zone 50-61.8% -> bougie de
confirmation -> entree, SL sous le 78.6%, TP a 2R.

Le detecteur de swing est un ZigZag base ATR **causal** : un pivot n'est
declare qu'au moment ou le prix s'est retourne de k*ATR, donc son indice de
confirmation est toujours posterieur a l'indice du pivot lui-meme. Aucun
signal n'utilise un pivot avant sa confirmation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr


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
                if direction != 0:
                    pivots.append({"i": ext_i, "i_confirm": i, "price": ext_p, "kind": "H"})
                else:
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
                     sl_cap_atr: float = 2.0, atr_n: int = 14) -> pd.DataFrame:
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
    """
    if exit_model not in ("fib", "atr", "fib_cap"):
        raise ValueError(
            f"exit_model inconnu : {exit_model!r} (attendu 'fib', 'atr' ou 'fib_cap')")

    a = atr(df, atr_n).to_numpy()
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    idx = df.index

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
        end = min(start + max_wait, len(df) - 1)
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
            # bougie de confirmation dans le sens de l'impulsion
            confirmed = (c[i] > o[i]) if long else (c[i] < o[i])
            if in_zone and confirmed:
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
