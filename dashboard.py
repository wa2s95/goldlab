#!/usr/bin/env python3
"""Dashboard live — mini application de suivi du journal de `live.py`.

Lit `live_signals.jsonl` (et son `.state.json` associe) pour repondre a trois
questions operationnelles, sans jamais toucher au broker :

  1. Que journalise le bot en ce moment (signaux, statut d'execution) ?
  2. Ou en est le R cumule du jour vis-a-vis de la limite de perte ?
  3. Le win rate glissant sur les N derniers trades resolus decroche-t-il de
     la distribution attendue en backtest ? (critere du kill-switch, cf.
     CLAUDE.md "Ce qu'il reste a faire")

Le point 3 resout chaque signal avec `research.resolve_fast` — le meme
resolveur causal que le reste du repo, jamais reimplemente — sur un CSV
historique fourni par l'utilisateur. Un signal trop recent pour avoir eu le
temps de toucher SL/TP/time-stop est marque "en cours", jamais compte.

Usage :
    streamlit run dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from goldlab.research import load_any, resolve_fast

st.set_page_config(page_title="goldlab — suivi live", layout="wide")


# --------------------------------------------------------------------------
# Chargement du journal
# --------------------------------------------------------------------------

@st.cache_data(ttl=30)
def load_journal(path: str) -> pd.DataFrame:
    rows = []
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["status"] = df.get("order.status", pd.Series(dtype=object)).fillna("inconnu")
    return df


def load_state(journal_path: str) -> dict | None:
    p = Path(journal_path).with_suffix(".state.json")
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

st.sidebar.title("goldlab")
st.sidebar.caption("Suivi du journal live — lecture seule, aucun ordre envoye.")
journal_path = st.sidebar.text_input("Journal", value="live_signals.jsonl")
daily_loss_limit = st.sidebar.number_input(
    "Limite de perte journaliere (R)", value=-2.0, step=0.5,
    help="Doit correspondre a --daily-loss-limit passe a live.py.")

df = load_journal(journal_path)

if df.empty:
    st.warning(f"Aucun signal dans `{journal_path}` pour l'instant. "
               f"Le journal se remplit au fil des cloture de bougies de `live.py`.")
    st.stop()

tab_overview, tab_risk, tab_killswitch = st.tabs(
    ["Vue d'ensemble", "Risque journalier", "Kill-switch (win rate glissant)"])


# --------------------------------------------------------------------------
# Onglet 1 : vue d'ensemble du journal
# --------------------------------------------------------------------------

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Signaux journalises", len(df))
    c2.metric("Ordres passes (filled/paper)",
              int(df["status"].isin(["filled", "paper"]).sum()))
    c3.metric("Refuses/rejetes (garde-fous)",
              int(df["status"].isin(["skipped", "rejected", "error"]).sum()))
    span = df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]
    c4.metric("Periode couverte", f"{span.days} j")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Signaux dans le temps")
        st.scatter_chart(df, x="timestamp", y="entry", color="side", height=320)
    with right:
        st.subheader("Repartition par statut")
        st.bar_chart(df["status"].value_counts())

    if "risk_atr" in df.columns and df["risk_atr"].notna().any():
        st.subheader("Risque a l'entree, en multiples d'ATR")
        st.bar_chart(df["risk_atr"].dropna())

    st.subheader("Derniers signaux")
    show_cols = [c for c in
                 ["timestamp", "side", "entry", "sl", "tp", "risk_atr", "status",
                  "order.reason"]
                 if c in df.columns]
    n_last = st.slider("Nombre de lignes", 10, min(500, len(df)), min(50, len(df)))
    st.dataframe(df[show_cols].tail(n_last).iloc[::-1], width='stretch',
                 hide_index=True)


# --------------------------------------------------------------------------
# Onglet 2 : R cumule du jour vs limite de perte
# --------------------------------------------------------------------------

with tab_risk:
    state = load_state(journal_path)
    if state is None:
        st.info("Pas de fichier d'etat (`*.state.json`) — normal si le bot ne "
                 "tourne pas avec --live-orders, ou n'a pas encore reconcilie de deal.")
    else:
        cum_R = state.get("cum_R", 0.0)
        breach = cum_R <= daily_loss_limit
        c1, c2, c3 = st.columns(3)
        c1.metric("Jour (heure serveur broker)", state.get("day", "?"))
        c2.metric("R cumule aujourd'hui", f"{cum_R:+.2f} R",
                  delta=f"limite {daily_loss_limit:+.2f} R",
                  delta_color="inverse")
        c3.metric("Deals reconcilies", len(state.get("processed_deal_tickets", [])))
        if breach:
            st.error("Limite de perte journaliere atteinte — `live.py` doit refuser "
                      "toute nouvelle entree tant que ce n'est pas repasse au-dessus.")
        else:
            st.success("Sous la limite de perte journaliere.")


# --------------------------------------------------------------------------
# Onglet 3 : kill-switch — win rate glissant vs distribution attendue
# --------------------------------------------------------------------------

with tab_killswitch:
    st.caption(
        "Resout chaque signal du journal avec `research.resolve_fast` (meme "
        "resolveur causal que le backtest) sur l'historique fourni, puis compare "
        "le win rate glissant sur les N derniers trades **resolus** a la "
        "distribution binomiale attendue sous l'hypothese backtest. "
        "Un signal trop recent pour avoir pu toucher SL/TP/time-stop est ignore, "
        "jamais compte comme perdant.")

    csv_path = st.text_input(
        "CSV historique couvrant la periode du journal (export MT5 ou Dukascopy)",
        value="")
    col1, col2, col3, col4 = st.columns(4)
    max_hold_bars = col1.number_input("max_hold_bars (time-stop)", value=32, min_value=1)
    spread_points = col2.number_input("spread (points, si pas de colonne 'spread')",
                                       value=25.0)
    expected_win_pct = col3.number_input("win rate attendu du backtest (%)",
                                          value=45.0, min_value=1.0, max_value=99.0)
    window = col4.number_input("fenetre glissante (trades)", value=50, min_value=10)

    if not csv_path:
        st.info("Renseigne un CSV pour activer ce controle.")
    elif not Path(csv_path).exists():
        st.error(f"Introuvable : {csv_path}")
    else:
        hist = load_any(csv_path)

        entered = df[df["status"].isin(["filled", "paper"])].copy()
        if entered.empty:
            st.warning("Aucun signal avec un ordre passe (filled/paper) dans le journal.")
        else:
            i_entry = hist.index.get_indexer(entered["timestamp"], method="nearest")
            ok = i_entry >= 0
            entered, i_entry = entered[ok], i_entry[ok]

            n = len(hist)
            can_resolve = i_entry + max_hold_bars < n - 1
            resolved = entered[can_resolve].copy()
            n_pending = int((~can_resolve).sum())

            if resolved.empty:
                st.warning("Aucun trade encore assez ancien pour etre resolu "
                            f"({n_pending} en cours).")
            else:
                ev = pd.DataFrame({
                    "i_entry": i_entry[can_resolve],
                    "side": np.where(resolved["side"] == "long", 1, -1),
                    "entry": resolved["entry"].to_numpy(),
                    "sl": resolved["sl"].to_numpy(),
                    "tp": resolved["tp"].to_numpy(),
                })
                out = resolve_fast(hist, ev, max_bars=int(max_hold_bars),
                                    spread_points=float(spread_points))
                out["timestamp"] = resolved["timestamp"].to_numpy()

                win = (out["R"] > 0).astype(int)
                roll = win.rolling(int(window), min_periods=int(window)).mean()

                p = expected_win_pct / 100.0
                se = np.sqrt(p * (1 - p) / window)
                lo, hi = p - 1.96 * se, p + 1.96 * se

                c1, c2, c3 = st.columns(3)
                c1.metric("Trades resolus", len(out))
                c2.metric("Win rate global", f"{100 * win.mean():.1f} %")
                c3.metric("En cours (ignores)", n_pending)

                chart_df = pd.DataFrame({
                    "timestamp": out["timestamp"],
                    "win_rate_glissant": roll,
                    "attendu": p,
                    "borne_basse_95%": lo,
                    "borne_haute_95%": hi,
                }).dropna(subset=["win_rate_glissant"])

                if chart_df.empty:
                    st.info(f"Il faut au moins {int(window)} trades resolus pour "
                              f"afficher la premiere valeur glissante "
                              f"({len(out)} disponibles).")
                else:
                    st.line_chart(chart_df, x="timestamp",
                                  y=["win_rate_glissant", "attendu",
                                     "borne_basse_95%", "borne_haute_95%"],
                                  height=360)
                    last = chart_df.iloc[-1]
                    if not (last["borne_basse_95%"] <= last["win_rate_glissant"]
                            <= last["borne_haute_95%"]):
                        st.error(
                            f"Kill-switch : win rate glissant "
                            f"({100 * last['win_rate_glissant']:.1f} %) hors de "
                            f"l'intervalle attendu "
                            f"[{100 * last['borne_basse_95%']:.1f} %, "
                            f"{100 * last['borne_haute_95%']:.1f} %]. "
                            f"Ce n'est pas une decision automatique — c'est le "
                            f"signal a verifier avant de laisser tourner le bot.")
                    else:
                        st.success("Win rate glissant dans l'intervalle attendu.")

                with st.expander("Detail des trades resolus"):
                    st.dataframe(
                        out[["timestamp", "side", "entry", "sl", "tp", "reason", "R"]]
                        .iloc[::-1],
                        width='stretch', hide_index=True)
