"""Triple barrier + meta-labels (Lopez de Prado).

Le meta-label vaut 1 si le R net du trade (apres couts : spread, slippage,
commission) est positif, 0 sinon. Ce n'est pas simplement "TP touche avant
SL" : un trade qui sort en timeout avec un prix favorable peut valoir 1, et a
l'inverse un "TP touche" reste soumis aux couts reels via R. Le modele
n'apprend donc PAS a predire la direction du marche (tache quasi impossible
en intraday) mais a predire si un signal deja genere merite d'etre pris.
C'est un probleme beaucoup plus facile et beaucoup plus stable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def drop_unresolvable(events: pd.DataFrame, n_bars: int) -> pd.DataFrame:
    """Ecarte les entrees posees sur la DERNIERE barre de l'historique.

    Une entree au close de la derniere barre n'a aucune barre suivante : ni SL
    ni TP ne peuvent etre atteints, et la resoudre reviendrait a la solder
    immediatement a son propre prix d'entree, c'est-a-dire a compter un trade
    fictif perdant du seul spread.

    Ce cas n'existait pas tant que `strategy.generate_signals` s'arretait a
    l'avant-derniere barre — mais cette borne rendait le bot live muet, la
    seule barre candidate a chaque reveil etant justement la derniere. La
    barre est donc desormais une barre de DECISION valide (c'est ce dont le
    live a besoin), et c'est la RESOLUTION qui refuse de statuer sur un trade
    dont l'avenir n'est pas encore ecrit.
    """
    if events.empty:
        return events
    return events[events["i_entry"].to_numpy().astype(int) < n_bars - 1]


def apply_triple_barrier(df: pd.DataFrame, events: pd.DataFrame,
                         max_bars: int = 192,
                         spread_points: float = 25.0,
                         point_value: float = 0.01,
                         slippage_points: float = 8.0) -> pd.DataFrame:
    """Resout chaque evenement et renvoie label / t1 / R net.

    Hypothese conservatrice sur l'ordre intra-barre : si SL et TP sont touches
    dans la MEME bougie, on compte une perte. C'est le seul choix honnete sans
    donnees tick.
    """
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    events = drop_unresolvable(events, n)

    # spread reel barre par barre si l'export MT5 le fournit, sinon hypothese fixe
    if "spread" in df.columns and df["spread"].notna().any():
        spr = df["spread"].to_numpy()
    else:
        spr = np.full(n, spread_points)

    out = []
    for t, e in events.iterrows():
        i0, side = int(e["i_entry"]), int(e["side"])
        cost = (spr[i0] + slippage_points) * point_value
        entry = e["entry"] + side * cost / 2      # on paie le spread a l'entree
        sl, tp = e["sl"], e["tp"]
        risk = abs(entry - sl)

        end = min(i0 + max_bars, n - 1)
        exit_i, exit_px, reason = end, df["close"].iloc[end], "timeout"

        for i in range(i0 + 1, end + 1):
            if side == 1:
                hit_sl, hit_tp = l[i] <= sl, h[i] >= tp
            else:
                hit_sl, hit_tp = h[i] >= sl, l[i] <= tp
            if hit_sl:                            # priorite au pire cas
                exit_i, exit_px, reason = i, sl, "sl"
                break
            if hit_tp:
                exit_i, exit_px, reason = i, tp, "tp"
                break

        pnl = side * (exit_px - entry) - cost / 2   # spread a la sortie
        R = pnl / risk if risk > 0 else 0.0
        label = int(R > 0)                          # label = R net positif, pas juste "TP touche"
        out.append({
            "t1": df.index[exit_i], "i_exit": exit_i, "label": label,
            "reason": reason, "pnl_price": pnl, "R": R,
        })

    # Affectation POSITIONNELLE et non join() : deux setups distincts peuvent
    # produire une entree sur la meme bougie, donc events.index contient des
    # doublons. Un join() sur index duplique fait un produit cartesien et
    # recopie le resultat du trade A sur le trade B (et gonfle le nombre de
    # lignes). Sur XAUUSD M15 2022-2026 cela ajoutait 4 lignes fantomes.
    res = pd.DataFrame(out)
    joined = events.copy()
    for col in res.columns:
        joined[col] = res[col].to_numpy()
    return joined


def sample_weights(events: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """Poids par unicite (Lopez de Prado ch.4).

    Deux trades qui se chevauchent partagent la meme information : sans
    ponderation, le modele sur-apprend les periodes ou les signaux se
    superposent.
    """
    counts = pd.Series(0.0, index=df.index)
    for _, e in events.iterrows():
        counts.iloc[int(e["i_entry"]):int(e["i_exit"]) + 1] += 1.0

    w = []
    for _, e in events.iterrows():
        seg = counts.iloc[int(e["i_entry"]):int(e["i_exit"]) + 1]
        w.append((1.0 / seg.replace(0, np.nan)).mean())
    s = pd.Series(w, index=events.index).fillna(1.0)
    return s / s.mean()
