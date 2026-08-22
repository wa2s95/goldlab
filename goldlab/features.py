"""Feature engineering strictement causal.

REGLE ABSOLUE : toute feature calculee a la barre t ne doit utiliser que des
informations disponibles a la CLOTURE de t. La verification est automatisee
dans tests/test_causality.py — ne jamais desactiver ce test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> pd.DataFrame:
    """MACD classique : colonnes `macd`, `signal`, `hist`.

    Les trois EMA sont recursives et `adjust=False` : la valeur en t ne depend
    que du passe, et tronquer l'historique apres t ne la modifie pas. C'est ce
    qui permet de l'utiliser comme confirmation d'entree sans casser
    `test_signaux_ne_dependent_pas_du_futur`.
    """
    ema_f = close.ewm(span=fast, adjust=False).mean()
    ema_s = close.ewm(span=slow, adjust=False).mean()
    line = ema_f - ema_s
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def momentum_confirmation(df: pd.DataFrame, mode: str = "none",
                          rsi_n: int = 14, rsi_band: float = 70.0,
                          macd_mode: str = "slope",
                          macd_fast: int = 12, macd_slow: int = 26,
                          macd_signal: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Masques (long_ok, short_ok) de confirmation d'elan, barre par barre.

    Renvoie deux tableaux booleens de la longueur de `df` : la barre i
    autorise-t-elle une entree longue / courte ? Une strategie de retracement
    s'en sert comme SECOND avis : la zone Fibonacci dit *ou* entrer, la
    confirmation dit si l'elan est effectivement en train de repartir dans le
    sens de l'impulsion, ou si le prix continue simplement de descendre a
    travers la zone.

    Modes :

    - "none"  : tout est autorise (comportement historique, defaut).
    - "rsi"   : le RSI doit se retourner DANS le sens du trade (rsi[i] >
      rsi[i-1] pour un achat) ET rester sous `rsi_band` (au-dessus de
      100 - rsi_band pour une vente).

      Le seuil porte donc tout le pouvoir discriminant, et son sens change
      avec sa valeur : a 70 il ne fait qu'ecarter les entrees deja
      surachetees ; a 45-50 il exige que le repli ait reellement refroidi
      l'elan avant d'acheter. Le retournement seul, lui, n'apporte presque
      rien sur cette strategie : la bougie de confirmation est deja haussiere,
      donc le RSI monte presque toujours. C'est mesure, pas suppose.
    - "macd"  : `macd_mode="slope"` demande un histogramme qui se redresse
      (hist[i] > hist[i-1] pour un achat) — c'est la lecture la plus reactive,
      et la seule qui ait un sens sur un retracement, ou le croisement a
      souvent deja eu lieu. `macd_mode="cross"` exige en plus que la ligne
      MACD soit du bon cote de sa ligne de signal, ce qui est plus lent mais
      plus selectif.
    - "both"  : les deux conditions simultanement.

    Toutes les comparaisons portent sur i et i-1 uniquement : rien du futur.
    Les barres ou l'indicateur n'est pas encore defini (NaN de chauffe)
    renvoient False — refuser un signal faute d'information vaut mieux que
    l'accepter par defaut.
    """
    if mode not in ("none", "rsi", "macd", "both"):
        raise ValueError(f"mode de confirmation inconnu : {mode!r} "
                         "(attendu 'none', 'rsi', 'macd' ou 'both')")
    if macd_mode not in ("slope", "cross"):
        raise ValueError(f"macd_mode inconnu : {macd_mode!r} (attendu 'slope' ou 'cross')")

    n = len(df)
    long_ok = np.ones(n, dtype=bool)
    short_ok = np.ones(n, dtype=bool)
    if mode == "none":
        return long_ok, short_ok

    if mode in ("rsi", "both"):
        r = rsi(df["close"], rsi_n).to_numpy()
        monte = np.zeros(n, dtype=bool)
        monte[1:] = r[1:] > r[:-1]
        descend = np.zeros(n, dtype=bool)
        descend[1:] = r[1:] < r[:-1]
        defini = np.isfinite(r)
        long_ok &= monte & defini & (r < rsi_band)
        short_ok &= descend & defini & (r > 100.0 - rsi_band)

    if mode in ("macd", "both"):
        m = macd(df["close"], macd_fast, macd_slow, macd_signal)
        hist = m["hist"].to_numpy()
        line, sig = m["macd"].to_numpy(), m["signal"].to_numpy()
        hausse = np.zeros(n, dtype=bool)
        hausse[1:] = hist[1:] > hist[:-1]
        baisse = np.zeros(n, dtype=bool)
        baisse[1:] = hist[1:] < hist[:-1]
        defini = np.isfinite(hist)
        long_ok &= hausse & defini
        short_ok &= baisse & defini
        if macd_mode == "cross":
            long_ok &= line > sig
            short_ok &= line < sig

    return long_ok, short_ok


def hurst(close: pd.Series, window: int = 200) -> pd.Series:
    """Exposant de Hurst glissant (>0.5 persistant, <0.5 mean-reverting)."""
    logp = np.log(close)

    def _h(x):
        lags = np.array([2, 4, 8, 16, 32])
        tau = [np.std(x[l:] - x[:-l]) for l in lags]
        tau = np.maximum(tau, 1e-12)
        return np.polyfit(np.log(lags), np.log(tau), 1)[0]

    return logp.rolling(window).apply(lambda x: _h(x.values), raw=False)


def build_features(df: pd.DataFrame, htf: str = "4h") -> pd.DataFrame:
    """Matrice de features causales."""
    f = pd.DataFrame(index=df.index)
    c = df["close"]

    a14 = atr(df, 14)
    f["atr_pct"] = a14 / c
    f["atr_ratio"] = a14 / atr(df, 96)          # vol court terme / vol journaliere
    f["adx"] = adx(df, 14)
    f["rsi"] = rsi(c, 14)
    f["hurst"] = hurst(c, 200)

    for h in (4, 12, 48, 96):
        f[f"ret_{h}"] = np.log(c / c.shift(h))
        f[f"z_{h}"] = (c - c.rolling(h).mean()) / c.rolling(h).std()

    f["vol_of_vol"] = f["atr_pct"].rolling(96).std()
    f["range_pos"] = (c - df["low"].rolling(96).min()) / (
        df["high"].rolling(96).max() - df["low"].rolling(96).min())
    f["body_ratio"] = (c - df["open"]).abs() / (df["high"] - df["low"]).replace(0, np.nan)
    f["upper_wick"] = (df["high"] - np.maximum(c, df["open"])) / a14
    f["lower_wick"] = (np.minimum(c, df["open"]) - df["low"]) / a14
    f["volume_z"] = (df["volume"] - df["volume"].rolling(96).mean()) / df["volume"].rolling(96).std()

    # --- contexte multi-timeframe : resample puis shift, pour eviter d'utiliser
    # une bougie HTF non encore cloturee.
    #
    # Le `.dropna()` est indispensable et non cosmetique. `resample()` cree une
    # bougie pour CHAQUE intervalle du calendrier, y compris les week-ends ou
    # l'or ne cote pas : ces bougies valent NaN. Sans le dropna, la fenetre
    # `rolling(20)` (20 bougies de 4 h = 3,3 jours) englobe presque toujours un
    # week-end, et un seul NaN suffit a rendre tout le resultat NaN — htf_vol
    # etait ainsi NaN 71 % du temps et htf_slope 23 %.
    #
    # L'effet etait invisible parce que le pipeline remplace les NaN par 0.0
    # (`np.nan_to_num` dans model.py) : le modele recevait « volatilite = 0 »
    # pour « valeur manquante », sur la majorite des barres.
    #
    # Retirer les bougies inexistantes ne casse pas la causalite : le `.shift(1)`
    # plus bas garantit qu'on n'utilise que la derniere bougie HTF CLOTUREE.
    htf_close = df["close"].resample(htf).last().dropna()
    htf_slope = np.log(htf_close / htf_close.shift(6))
    htf_vol = htf_close.pct_change().rolling(20).std()
    f["htf_slope"] = htf_slope.shift(1).reindex(df.index, method="ffill")
    f["htf_vol"] = htf_vol.shift(1).reindex(df.index, method="ffill")

    # --- sessions (UTC)
    hour = df.index.hour
    f["sess_asia"] = ((hour >= 0) & (hour < 7)).astype(float)
    f["sess_london"] = ((hour >= 7) & (hour < 13)).astype(float)
    f["sess_overlap"] = ((hour >= 13) & (hour < 17)).astype(float)
    f["sess_ny"] = ((hour >= 17) & (hour < 22)).astype(float)
    f["dow"] = df.index.dayofweek.astype(float)

    return f.replace([np.inf, -np.inf], np.nan)
