"""Socle commun aux scripts de recherche : resolution rapide et segments.

`resolve_fast` est une reimplementation vectorisee de
`labeling.apply_triple_barrier`. Elle existe uniquement pour la vitesse : un
balayage evalue des centaines de configurations et la boucle Python d'origine
est trop lente. **`apply_triple_barrier` reste la source de verite** ; leur
equivalence stricte est verifiee sur toutes les strategies du registre par
`tests/test_research.py::test_resolve_fast_equivaut_a_la_reference`.

Les segments sont definis ici une fois pour toutes. Le decoupage est celui de
`SCALPING.md` et il n'est PAS arbitraire :

  - `train` sert a choisir. C'est le seul segment ou l'on a le droit de
    regarder plusieurs configurations et d'en preferer une.
  - `test` est le meme actif, la meme epoque, le meme broker, mais jamais
    consulte pendant le choix. Il mesure le sur-apprentissage.
  - `2013-2020` et `2021` sont d'autres regimes de marche ET d'autres donnees
    (Dukascopy). Ils mesurent si l'avantage survit a un changement de regime,
    ce qui est une question differente et plus severe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_dukascopy, load_mt5_csv
from .labeling import drop_unresolvable

POINT_VALUE = 0.01          # 1 point XAUUSD = 0.01 $
SLIPPAGE_POINTS = 8.0       # hypothese pessimiste, identique au reste du projet

MAIN_CSV = "data/XAUUSD_M15_202204200100_202607240200.csv"
OOS_CSV = [
    "data/xauusd-m15-bid-2013-01-01-2020-12-31.csv",
    "data/xauusd-m15-bid-2021-01-01-2022-04-19.csv",
]
TRAIN_END = "2024-10-31"


def load_any(path: str) -> pd.DataFrame:
    """Detecte le format (export MT5 ou dukascopy-node) et charge.

    ATTENTION au referentiel horaire : l'export MT5 est en heure serveur du
    broker, l'export Dukascopy en UTC (voir l'en-tete de `data.py`). Aucune
    strategie du registre n'utilise l'heure absolue, donc les comparer entre
    segments reste licite — mais toute strategie de session devra corriger ce
    decalage explicitement.
    """
    head = open(path, encoding="utf-8", errors="ignore").readline().lower()
    return load_dukascopy(path) if "timestamp" in head else load_mt5_csv(path)


def load_combined(paths: list[str] | None = None) -> pd.DataFrame:
    """Concatene tous les jeux en une serie continue, a spread UNIFORME.

    Motivation : en H4, chaque fichier pris isolement donne 50 a 300 trades,
    tres en dessous des ~200 exiges par la regle 6 de CLAUDE.md pour conclure.
    Mis bout a bout, les trois couvrent 2013-2026 sans chevauchement et sans
    trou (2020-12-30 / 2021-01-03 / 2022-04-18 / 2022-04-20), ce qui rend
    l'echelle H4 mesurable.

    La colonne `spread` est DELIBEREMENT supprimee. Seul le fichier MT5 en a
    une (~6 points), les fichiers Dukascopy n'en ont pas : les garder
    reviendrait a facturer 6 points sur 2022-2026 et l'hypothese forfaitaire
    (25 points par defaut) sur 2013-2021, soit un cout 4 fois plus eleve sur
    la partie qui sert justement de validation. C'est le confondant identifie
    dans RESULTATS_STRATEGIES.md §5 ; ici on l'elimine par construction en
    imposant la meme hypothese partout.
    """
    paths = paths or ([OOS_CSV[0], OOS_CSV[1], MAIN_CSV])
    parts = []
    for p in paths:
        d = load_any(p)
        parts.append(d.drop(columns=["spread"], errors="ignore"))
    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out["spread"] = np.nan          # force le repli sur l'hypothese uniforme
    return out


def resolve_fast(df: pd.DataFrame, ev: pd.DataFrame, max_bars: int,
                 spread_points: float = 25.0,
                 slippage_points: float = SLIPPAGE_POINTS) -> pd.DataFrame:
    """Triple barriere vectorisee. Equivalente a `apply_triple_barrier`.

    Meme convention conservatrice : si SL et TP sont touches dans la MEME
    bougie, on compte une perte (`j_sl <= j_tp`).
    """
    h, l, c = (df[x].to_numpy() for x in ("high", "low", "close"))
    n = len(df)
    ev = drop_unresolvable(ev, n)          # meme regle que la reference
    if "spread" in df.columns and df["spread"].notna().any():
        spr = df["spread"].to_numpy()
    else:
        spr = np.full(n, spread_points)

    i0s = ev["i_entry"].to_numpy().astype(int)
    sides = ev["side"].to_numpy().astype(int)
    sls, tps = ev["sl"].to_numpy(), ev["tp"].to_numpy()
    entries = ev["entry"].to_numpy()

    cost = (spr[i0s] + slippage_points) * POINT_VALUE
    eff_entry = entries + sides * cost / 2
    risk = np.abs(eff_entry - sls)

    exit_i = np.empty(len(ev), dtype=int)
    exit_px = np.empty(len(ev))
    reason = np.empty(len(ev), dtype=object)
    BIG = 1 << 30

    for j in range(len(ev)):
        i0, s = i0s[j], sides[j]
        end = min(i0 + max_bars, n - 1)
        hh, ll = h[i0 + 1:end + 1], l[i0 + 1:end + 1]
        if s == 1:
            m_sl, m_tp = ll <= sls[j], hh >= tps[j]
        else:
            m_sl, m_tp = hh >= sls[j], ll <= tps[j]
        j_sl = int(m_sl.argmax()) if m_sl.any() else BIG
        j_tp = int(m_tp.argmax()) if m_tp.any() else BIG

        if j_sl <= j_tp and j_sl != BIG:        # egalite = meme bougie -> perte
            exit_i[j], exit_px[j], reason[j] = i0 + 1 + j_sl, sls[j], "sl"
        elif j_tp != BIG:
            exit_i[j], exit_px[j], reason[j] = i0 + 1 + j_tp, tps[j], "tp"
        else:
            exit_i[j], exit_px[j], reason[j] = end, c[end], "timeout"

    pnl = sides * (exit_px - eff_entry) - cost / 2
    R = np.where(risk > 0, pnl / np.maximum(risk, 1e-12), 0.0)

    # Affectation positionnelle : voir la note dans labeling.apply_triple_barrier,
    # ev.index peut contenir des doublons.
    out = ev.copy()
    out["t1"] = df.index[exit_i]
    out["i_exit"] = exit_i
    out["label"] = (R > 0).astype(int)
    out["reason"] = reason
    out["pnl_price"] = pnl
    out["R"] = R
    out["cost_over_risk"] = cost / np.maximum(risk, 1e-12)
    out["hold_bars"] = exit_i - i0s
    return out


def summarize(ev: pd.DataFrame, min_n: int = 30) -> dict:
    """Metriques d'un segment. `t` est le t-stat de l'esperance en R."""
    if len(ev) < min_n:
        return {"n": len(ev)}
    R = ev["R"]
    t = R.mean() / R.std() * np.sqrt(len(R)) if R.std() > 0 else np.nan
    return {
        "n": len(R),
        "exp_R": round(float(R.mean()), 4),
        "t": round(float(t), 2),
        "win_%": round(100 * float((R > 0).mean()), 1),
        "hold_med_bars": int(ev["hold_bars"].median()),
        "hold_p90": int(ev["hold_bars"].quantile(0.90)),
        "tp_%": round(100 * float((ev["reason"] == "tp").mean()), 1),
        "timeout_%": round(100 * float((ev["reason"] == "timeout").mean()), 1),
        "cost/risk": round(float(ev["cost_over_risk"].median()), 3),
        "risk_$": round(float(ev["risk"].median()), 2),
    }


def apply_barriers(base: pd.DataFrame, model: str, rr: float,
                   sl_atr: float = np.nan, sl_cap_atr: float = np.nan) -> pd.DataFrame:
    """Repositionne SL/TP sur des entrees deja generees.

    Les entrees ne dependent d'AUCUN parametre de sortie — c'est garanti pour
    toutes les strategies du registre par
    `tests/test_strategies.py::test_le_modele_de_sortie_ne_change_pas_les_entrees`.
    On genere donc les signaux une fois par jeu de parametres d'ENTREE, et on
    ne recalcule ici que les barrieres. C'est ce qui rend un balayage de
    plusieurs centaines de configurations praticable, et ca garantit que toutes
    les lignes comparent bien exactement les memes trades.

    `base` doit avoir ete produit avec `exit_model="fib"` : sa colonne `risk`
    porte alors le risque geometrique brut, dont `fib_cap` a besoin.
    """
    ev = base.copy()
    a = ev["atr_entry"].to_numpy()
    if model == "atr":
        risk = sl_atr * a
    elif model == "fib_cap":
        risk = np.minimum(ev["risk"].to_numpy(), sl_cap_atr * a)
    else:                                     # "fib" : barrieres d'origine
        risk = ev["risk"].to_numpy()
    ev["risk"] = risk
    ev["sl"] = ev["entry"] - ev["side"] * risk
    ev["tp"] = ev["entry"] + ev["side"] * rr * risk
    return ev
