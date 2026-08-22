"""Registre de strategies d'ENTREE interchangeables.

Motivation : `RESULTATS.md` rejette l'hypothese Fibonacci sur 12,3 ans. Le
pipeline de validation, lui, n'est pas en cause — il a correctement dit non.
Ce module permet donc de brancher d'AUTRES generateurs de signaux sur
exactement la meme machinerie (triple barriere, meta-labeling, walk-forward
purge, p-value degonflee) sans rien reecrire.

CONTRAT COMMUN. Toute fonction du registre renvoie un DataFrame indexe par
`t_entry` avec au minimum :

    i_entry, side (+1/-1), entry, sl, tp, risk, atr_entry

C'est le schema exact produit par `strategy.generate_signals`, donc
`apply_triple_barrier`, `sample_weights`, `backtest` et `model` fonctionnent
sans adaptation.

REGLES CAUSALES, valables pour toutes les strategies du registre :

1. La decision a la barre i n'utilise que de l'information disponible a la
   CLOTURE de i. Concretement : toute fenetre glissante qui doit exclure la
   barre courante est explicitement `.shift(1)`.
2. L'entree se fait au `close` de la barre de decision — jamais a l'open de
   la suivante (ce serait moins conservateur) ni au close de la suivante.
3. Un signal ne se declenche que sur TRANSITION de la condition (front
   montant), pas tant qu'elle reste vraie. Sans cela un breakout genere un
   signal par barre pendant toute la poussee et gonfle artificiellement le
   nombre de trades.

Ces trois points sont verifies automatiquement pour CHAQUE strategie du
registre par `tests/test_strategies.py` — qui itere sur `REGISTRY`, donc une
strategie ajoutee ici est testee sans action supplementaire.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .features import atr, adx, rsi

# --------------------------------------------------------------------------
# Registre
# --------------------------------------------------------------------------

REGISTRY: dict[str, Callable[..., pd.DataFrame]] = {}


def register(name: str) -> Callable:
    """Decorateur d'enregistrement d'une strategie d'entree."""
    def deco(fn: Callable[..., pd.DataFrame]) -> Callable[..., pd.DataFrame]:
        REGISTRY[name] = fn
        fn.strategy_name = name          # type: ignore[attr-defined]
        return fn
    return deco


def get_strategy(name: str) -> Callable[..., pd.DataFrame]:
    if name not in REGISTRY:
        raise ValueError(
            f"strategie inconnue : {name!r} (disponibles : {sorted(REGISTRY)})")
    return REGISTRY[name]


# --------------------------------------------------------------------------
# Placement des barrieres — partage par toutes les strategies
# --------------------------------------------------------------------------

EXIT_MODELS = ("fib", "geo", "atr", "fib_cap", "geo_cap")

# "fib"/"fib_cap" sont les noms historiques de `strategy.py`. Sur une strategie
# non-Fibonacci le stop dit "geometrique" est celui que la strategie propose
# elle-meme (bord oppose du canal, bande de Bollinger, borne de l'ORB...).
# Les alias "geo"/"geo_cap" existent pour que le code reste lisible ailleurs.
_ALIAS = {"geo": "fib", "geo_cap": "fib_cap"}


def place_barriers(entry: float, side: int, atr_i: float, geo_stop: float | None,
                   *, exit_model: str = "fib_cap", rr: float = 2.0,
                   sl_atr: float = 1.0, sl_cap_atr: float = 3.0,
                   min_risk_atr: float = 0.2) -> tuple[float, float, float] | None:
    """Renvoie (risk, sl, tp), ou None si le setup est degenere.

    Trois modeles, identiques a ceux valides dans `SCALPING.md` :

    - "fib"/"geo"          : stop geometrique propose par la strategie.
    - "atr"                : stop = sl_atr x ATR, independant de la geometrie.
    - "fib_cap"/"geo_cap"  : stop geometrique, rapproche s'il depasse
                             sl_cap_atr x ATR. C'est le compromis retenu dans
                             SCALPING.md §5 : la geometrie est conservee sur la
                             grande majorite des trades, seule la queue de
                             distribution (celle qui produit les detentions de
                             11 h a 48 h) est coupee.

    `min_risk_atr` est un garde-fou de QUALITE DU SIGNAL, pas de
    dimensionnement : une entree collee a son propre stop produit un R
    mecaniquement instable et un cout/risque explosif. Le setup est rejete.
    """
    model = _ALIAS.get(exit_model, exit_model)
    if model not in ("fib", "atr", "fib_cap"):
        raise ValueError(
            f"exit_model inconnu : {exit_model!r} (attendu {EXIT_MODELS})")
    if not np.isfinite(atr_i) or atr_i <= 0:
        return None

    # Le garde-fou s'evalue AVANT le choix du modele et le rejet vaut pour les
    # trois. Sinon le mode "atr" accepterait des setups que "fib" refuse, et le
    # modele de sortie changerait la liste des entrees — exactement ce que
    # `tests/test_exits.py` interdit.
    if geo_stop is not None and np.isfinite(geo_stop):
        geo_risk = abs(entry - geo_stop)
        if geo_risk < min_risk_atr * atr_i:
            return None                      # setup degenere : entree collee au stop
    else:
        geo_risk = None

    if model == "atr" or geo_risk is None:
        # Sans stop geometrique disponible, "fib" et "fib_cap" degenerent en
        # "atr" plutot que de produire un stop arbitraire.
        risk = sl_atr * atr_i
    else:
        risk = geo_risk if model == "fib" else min(geo_risk, sl_cap_atr * atr_i)

    if not np.isfinite(risk) or risk <= 0:
        return None

    sl = entry - side * risk
    tp = entry + side * rr * risk
    return float(risk), float(sl), float(tp)


def _events_frame(rows: list[dict]) -> pd.DataFrame:
    """Assemble le DataFrame d'evenements au schema commun."""
    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev
    return ev.set_index("t_entry").sort_index()


def _rising_edge(cond: np.ndarray) -> np.ndarray:
    """Front montant : vrai en i seulement si faux en i-1.

    Evite qu'une condition qui reste vraie 40 barres produise 40 signaux.
    """
    out = np.zeros(len(cond), dtype=bool)
    out[1:] = cond[1:] & ~cond[:-1]
    return out


def _apply_cooldown(idx: np.ndarray, cooldown: int) -> np.ndarray:
    """Ne garde qu'un signal tous les `cooldown` barres au minimum."""
    if cooldown <= 0 or len(idx) == 0:
        return idx
    kept, last = [], -10**9
    for i in idx:
        if i - last >= cooldown:
            kept.append(i)
            last = i
    return np.asarray(kept, dtype=int)


def _ohlc(df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    return tuple(df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))


# --------------------------------------------------------------------------
# 1. Donchian breakout — suivi de tendance
# --------------------------------------------------------------------------

@register("donchian")
def signals_donchian(df: pd.DataFrame, *, n: int = 48, exit_n: int = 24,
                     min_adx: float = 0.0, cooldown: int = 8,
                     exit_model: str = "fib_cap", rr: float = 2.0,
                     sl_atr: float = 1.0, sl_cap_atr: float = 3.0,
                     atr_n: int = 14) -> pd.DataFrame:
    """Cassure du plus haut / plus bas des `n` barres precedentes.

    C'est la strategie de suivi de tendance la plus documentee qui soit
    (Donchian, puis les Turtles). Son interet ici n'est pas l'originalite :
    c'est qu'elle est structurellement l'OPPOSE de la strategie Fibonacci
    rejetee. Fibonacci achete un retracement — il parie que le mouvement
    s'epuise puis repart. Donchian achete l'extension — il parie que le
    mouvement continue. Si l'or M15 a une structure exploitable, les deux ne
    peuvent pas echouer pour la meme raison.

    Le canal est calcule sur [i-n, i-1] via `.shift(1)` : la barre courante en
    est exclue, sinon `close[i] > max(high[:i+1])` serait impossible a
    satisfaire et le signal serait defini a l'envers.

    Stop geometrique : bord oppose du canal court (`exit_n`), la sortie
    classique du systeme des Turtles.
    """
    a = atr(df, atr_n).to_numpy()
    o, h, l, c = _ohlc(df)
    idx = df.index

    up = df["high"].rolling(n).max().shift(1).to_numpy()
    dn = df["low"].rolling(n).min().shift(1).to_numpy()
    ex_up = df["high"].rolling(exit_n).max().shift(1).to_numpy()
    ex_dn = df["low"].rolling(exit_n).min().shift(1).to_numpy()

    adx_v = adx(df, 14).to_numpy() if min_adx > 0 else np.full(len(df), np.inf)

    long_c = _rising_edge(np.nan_to_num(c > up, nan=False)) & (adx_v >= min_adx)
    short_c = _rising_edge(np.nan_to_num(c < dn, nan=False)) & (adx_v >= min_adx)

    rows = []
    cand = np.flatnonzero(long_c | short_c)
    for i in _apply_cooldown(cand, cooldown):
        side = 1 if long_c[i] else -1
        entry = c[i]
        geo = ex_dn[i] if side == 1 else ex_up[i]
        b = place_barriers(entry, side, a[i], geo, exit_model=exit_model, rr=rr,
                           sl_atr=sl_atr, sl_cap_atr=sl_cap_atr)
        if b is None:
            continue
        risk, sl, tp = b
        rows.append({
            "t_entry": idx[i], "i_entry": int(i), "side": side, "entry": entry,
            "sl": sl, "tp": tp, "risk": risk, "atr_entry": a[i],
            "chan_width_atr": (up[i] - dn[i]) / a[i] if a[i] > 0 else np.nan,
            "breakout_ext_atr": abs(entry - (up[i] if side == 1 else dn[i])) / a[i],
        })
    return _events_frame(rows)


# --------------------------------------------------------------------------
# 2. Fade d'exces — retour a la moyenne
# --------------------------------------------------------------------------

@register("meanrev")
def signals_meanrev(df: pd.DataFrame, *, n: int = 96, z_entry: float = 2.2,
                    max_adx: float = 100.0, rsi_confirm: bool = True,
                    cooldown: int = 8, exit_model: str = "fib_cap",
                    rr: float = 2.0, sl_atr: float = 1.0,
                    sl_cap_atr: float = 3.0, atr_n: int = 14) -> pd.DataFrame:
    """Achat/vente contre un ecart extreme a la moyenne (z-score).

    Troisieme famille structurelle, distincte des deux autres : ni
    continuation ni retracement de tendance, mais pari sur le fait qu'un
    ecart statistique se referme.

    `max_adx` sert de filtre de REGIME et non de reglage cosmetique : le
    retour a la moyenne n'a de sens qu'en marche sans direction. Dans une
    tendance forte, "trop haut" reste trop haut pendant des jours — c'est le
    mode d'echec classique de cette famille, et le filtre le rend explicite
    plutot que de le laisser polluer les resultats.

    La moyenne et l'ecart-type incluent la barre i, ce qui est licite : ils
    sont calculables a la cloture de i. Aucun `.shift` n'est donc requis ici,
    contrairement au canal de Donchian.
    """
    a = atr(df, atr_n).to_numpy()
    o, h, l, c = _ohlc(df)
    idx = df.index

    ma = df["close"].rolling(n).mean()
    sd = df["close"].rolling(n).std()
    z = ((df["close"] - ma) / sd.replace(0, np.nan)).to_numpy()
    ma_v, sd_v = ma.to_numpy(), sd.to_numpy()

    adx_v = adx(df, 14).to_numpy() if max_adx < 100 else np.full(len(df), -np.inf)
    r = rsi(df["close"], 14).to_numpy() if rsi_confirm else None

    calm = adx_v <= max_adx
    long_c = _rising_edge(np.nan_to_num(z <= -z_entry, nan=False)) & calm
    short_c = _rising_edge(np.nan_to_num(z >= z_entry, nan=False)) & calm
    if r is not None:
        # confirmation d'exces : le z-score seul se declenche aussi sur une
        # simple derive lente de la moyenne.
        long_c &= np.nan_to_num(r <= 30, nan=False)
        short_c &= np.nan_to_num(r >= 70, nan=False)

    rows = []
    for i in _apply_cooldown(np.flatnonzero(long_c | short_c), cooldown):
        side = 1 if long_c[i] else -1
        entry = c[i]
        # stop geometrique : prolongation de l'exces d'un demi-ecart-type
        geo = entry - side * 0.5 * sd_v[i]
        b = place_barriers(entry, side, a[i], geo, exit_model=exit_model, rr=rr,
                           sl_atr=sl_atr, sl_cap_atr=sl_cap_atr)
        if b is None:
            continue
        risk, sl, tp = b
        rows.append({
            "t_entry": idx[i], "i_entry": int(i), "side": side, "entry": entry,
            "sl": sl, "tp": tp, "risk": risk, "atr_entry": a[i],
            "z_entry": z[i], "dist_ma_atr": (entry - ma_v[i]) / a[i] if a[i] > 0 else np.nan,
        })
    return _events_frame(rows)


# --------------------------------------------------------------------------
# 3. Pullback sur moyenne mobile dans le sens de la tendance
# --------------------------------------------------------------------------

@register("ma_pullback")
def signals_ma_pullback(df: pd.DataFrame, *, fast: int = 50, slow: int = 200,
                        cooldown: int = 8, exit_model: str = "fib_cap",
                        rr: float = 2.0, sl_atr: float = 1.0,
                        sl_cap_atr: float = 3.0, atr_n: int = 14) -> pd.DataFrame:
    """Tendance definie par EMA(slow), entree sur rejet de l'EMA(fast).

    Famille intermediaire : comme Fibonacci elle achete un repli, mais le
    repli est defini par une moyenne mobile — un niveau qui ne depend pas de
    la detection d'un pivot. Elle sert donc de temoin : si `donchian` et
    `meanrev` echouent mais que celle-ci reussit, l'avantage viendrait de la
    structure de tendance et non du ZigZag ; si elle echoue comme Fibonacci,
    c'est la famille "achat de repli" entiere qui est en cause sur cet actif.

    Entree : la barre touche l'EMA rapide (meche) mais cloture du bon cote,
    avec la tendance lente alignee. Stop geometrique sous l'extreme de la
    barre de rejet.
    """
    a = atr(df, atr_n).to_numpy()
    o, h, l, c = _ohlc(df)
    idx = df.index

    ef = df["close"].ewm(span=fast, adjust=False).mean().to_numpy()
    es = df["close"].ewm(span=slow, adjust=False).mean().to_numpy()

    warm = np.arange(len(df)) >= slow
    up_trend = (ef > es) & warm
    dn_trend = (ef < es) & warm

    touch_up = (l <= ef) & (c > ef) & (c > o)
    touch_dn = (h >= ef) & (c < ef) & (c < o)

    long_c = _rising_edge(np.nan_to_num(up_trend & touch_up, nan=False))
    short_c = _rising_edge(np.nan_to_num(dn_trend & touch_dn, nan=False))

    rows = []
    for i in _apply_cooldown(np.flatnonzero(long_c | short_c), cooldown):
        side = 1 if long_c[i] else -1
        entry = c[i]
        geo = l[i] if side == 1 else h[i]     # extreme de la barre de rejet
        b = place_barriers(entry, side, a[i], geo, exit_model=exit_model, rr=rr,
                           sl_atr=sl_atr, sl_cap_atr=sl_cap_atr)
        if b is None:
            continue
        risk, sl, tp = b
        rows.append({
            "t_entry": idx[i], "i_entry": int(i), "side": side, "entry": entry,
            "sl": sl, "tp": tp, "risk": risk, "atr_entry": a[i],
            "trend_gap_atr": (ef[i] - es[i]) / a[i] if a[i] > 0 else np.nan,
            "wick_atr": abs(entry - geo) / a[i] if a[i] > 0 else np.nan,
        })
    return _events_frame(rows)


# --------------------------------------------------------------------------
# 4. Adaptateur de la strategie Fibonacci historique
# --------------------------------------------------------------------------

@register("fib")
def signals_fib(df: pd.DataFrame, *, k: float = 3.0, fib_hi: float = 0.786,
                exit_model: str = "fib_cap", rr: float = 3.0,
                sl_atr: float = 1.0, sl_cap_atr: float = 3.0,
                atr_n: int = 14, entry_in_zone: bool = False,
                confirm: str = "none",
                confirm_wait: bool = True, rsi_band: float = 70.0,
                macd_mode: str = "slope",
                **kw) -> pd.DataFrame:
    """Strategie historique, exposee dans le registre comme REFERENCE.

    Elle n'est pas la pour etre reutilisee mais pour etre battue : toute
    nouvelle strategie doit etre comparee a elle sur les memes segments, avec
    la meme machinerie. Ses defauts sont ceux retenus dans SCALPING.md §5.

    `confirm` / `rsi_band` / `macd_mode` sont declares explicitement plutot
    que laisses a `**kw` : `live.build_strategy_kwargs` valide les noms de
    parametres contre cette signature, et un nom absent y est refuse au
    demarrage. Les laisser implicites reviendrait a ne pas pouvoir les passer
    au bot.
    """
    from .strategy import generate_signals
    return generate_signals(df, k=k, fib_hi=fib_hi, rr=rr,
                            exit_model="fib" if exit_model in ("fib", "geo") else
                            ("atr" if exit_model == "atr" else "fib_cap"),
                            sl_atr=sl_atr, sl_cap_atr=sl_cap_atr, atr_n=atr_n,
                            entry_in_zone=bool(entry_in_zone),
                            confirm=confirm, confirm_wait=bool(confirm_wait),
                            rsi_band=rsi_band, macd_mode=macd_mode, **kw)
