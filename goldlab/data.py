"""Chargement des donnees OHLCV.

Supporte l'export standard MT5 (Outils > Historique > Exporter) et un CSV
generique. Le reste du pipeline suppose un index datetime trie et des
colonnes open/high/low/close/volume/spread — mais PAS necessairement en UTC.

load_mt5_csv() ne convertit aucune heure : les colonnes <DATE> <TIME> d'un
export MT5 sont en heure serveur du broker, jamais en UTC, et sont gardees
telles quelles. C'est deliberement le meme referentiel que celui utilise par
goldlab/live.py (voir fetch_history()), qui ne convertit plus non plus vers
l'UTC. strategy.py n'a aucune feature horaire absolue : le seul invariant a
preserver est que live et backtest restent dans le meme referentiel — melanger
un CSV en heure serveur avec un live converti en UTC (ou l'inverse) decale tous
les signaux d'un nombre d'heures fixe (voir compare_live_backtest.py).

load_dukascopy() est different : les exports dukascopy-node sont en UTC par
construction, donc son index est bien en UTC. Ne pas melanger un CSV Dukascopy
avec un journal live produit par live.py sans corriger ce decalage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED = ["open", "high", "low", "close"]


def load_mt5_csv(path: str) -> pd.DataFrame:
    """Lit un export MT5 (tab-separated, colonnes <DATE> <TIME> <OPEN> ...)."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip().strip("<>").lower() for c in df.columns]

    if "date" in df.columns and "time" in df.columns:
        ts = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
    elif "datetime" in df.columns:
        ts = pd.to_datetime(df["datetime"])
    elif "time" in df.columns:
        ts = pd.to_datetime(df["time"])
    else:
        raise ValueError("Aucune colonne temporelle reconnue.")

    df = df.rename(columns={"tickvol": "volume", "vol": "real_volume"})
    df.index = pd.DatetimeIndex(ts, name="time")

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing}")

    if "volume" not in df.columns:
        df["volume"] = np.nan
    if "spread" not in df.columns:
        df["spread"] = np.nan

    df = df[REQUIRED + ["volume", "spread"]].astype(float)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def load_dukascopy(path: str) -> pd.DataFrame:
    """Lit un CSV produit par `npx dukascopy-node` (timestamp en ms epoch).

    Pas de colonne spread : le pipeline retombera sur l'hypothese fixe passee
    a apply_triple_barrier(). Sur l'or 2013-2020, 20-35 points est realiste.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop(columns=["timestamp"])
    else:
        ts = pd.to_datetime(df.iloc[:, 0], utc=True).dt.tz_localize(None)
        df = df.iloc[:, 1:]
        df.columns = ["open", "high", "low", "close"] + list(df.columns[4:])

    df.index = pd.DatetimeIndex(ts, name="time")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes: {missing}")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    df["spread"] = np.nan
    df = df[REQUIRED + ["volume", "spread"]].astype(float)
    return df[~df.index.duplicated(keep="first")].sort_index()


def synthetic_gold(n_bars: int = 200_000, seed: int = 7,
                   start: str = "2018-01-01", freq: str = "15min") -> pd.DataFrame:
    """Serie synthetique aux proprietes proches de l'or M15.

    Volatilite stochastique (regimes), micro-tendances persistantes, fat tails.
    Sert UNIQUEMENT a valider la plomberie du pipeline, jamais a conclure quoi
    que ce soit sur la rentabilite d'une strategie.
    """
    rng = np.random.default_rng(seed)

    # volatilite a regimes (chaine de Markov a 3 etats)
    states = np.zeros(n_bars, dtype=int)
    P = np.array([[0.995, 0.004, 0.001],
                  [0.006, 0.990, 0.004],
                  [0.002, 0.010, 0.988]])
    for i in range(1, n_bars):
        states[i] = rng.choice(3, p=P[states[i - 1]])
    vol_levels = np.array([0.0006, 0.0012, 0.0028])
    sigma = vol_levels[states]

    # composante tendancielle persistante (OU process)
    drift = np.zeros(n_bars)
    for i in range(1, n_bars):
        drift[i] = 0.985 * drift[i - 1] + rng.normal(0, 0.00008)

    shocks = rng.standard_t(df=4, size=n_bars) / np.sqrt(4 / 2)
    ret = drift + sigma * shocks
    close = 1300.0 * np.exp(np.cumsum(ret))

    idx = pd.date_range(start=start, periods=n_bars, freq=freq, tz=None)
    open_ = np.r_[close[0], close[:-1]]
    wick = sigma * close * rng.uniform(0.3, 1.8, n_bars)
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": rng.integers(50, 600, n_bars).astype(float),
         "spread": (18 + 25 * (sigma / vol_levels[0] - 1)).clip(15, 90)},
        index=pd.DatetimeIndex(idx, name="time"),
    )
    # marche ferme le week-end
    return df[df.index.dayofweek < 5]
