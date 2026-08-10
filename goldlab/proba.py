"""Probabilite directionnelle calibree, et mesure de ce qu'elle vaut.

Ce module repond a la question « quelle est la probabilite que l'or monte
dans les N prochaines heures ? ». C'est une question differente de celle du
meta-labeling (`model.py`), qui note un signal deja genere. Elle est aussi
nettement plus difficile — d'ou l'insistance ci-dessous sur la MESURE de la
qualite de la probabilite, et pas seulement sur sa production.

Un chiffre comme « 63 % de chance de hausse » n'a aucune valeur en soi. Trois
choses le rendent exploitable, et elles sont toutes calculees ici :

1. **La calibration.** Quand le modele annonce 60 %, la hausse doit survenir
   ~60 % du temps. Un modele peut trier parfaitement et rester grossierement
   mal calibre. On mesure ca par le score de Brier et par une table de
   fiabilite, et on corrige par regression isotonique ajustee UNIQUEMENT sur
   le passe.

2. **Le gain par rapport au taux de base.** Si l'or monte 51 % du temps,
   annoncer « 51 % » en permanence donne deja un bon score de Brier sans rien
   savoir. La seule mesure honnete est le *Brier Skill Score* : le gain
   relatif face a cette prevision constante. BSS <= 0 signifie que le modele
   n'apporte rien, quel que soit son taux de bonnes reponses.

3. **Le seuil de rentabilite.** Une probabilite juste ne suffit pas a gagner
   de l'argent : il faut que l'ecart a 50 % depasse le cout aller-retour.
   `edge_requis()` donne le seuil a franchir.

CAUSALITE. La cible regarde `horizon` barres dans le futur, donc deux
echantillons distants de moins de `horizon` partagent de l'information. Deux
precautions, non negociables :

  - `stride=horizon` par defaut : on n'echantillonne que des cibles
    DISJOINTES. Sans ca, 100 000 barres donnent l'illusion de 100 000
    observations independantes alors qu'il y en a ~3 000, et tous les
    intervalles de confiance sont faux d'un facteur 6.
  - purge + embargo de `horizon` barres entre entrainement et test, comme
    dans `model.purged_walk_forward`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import atr, build_features
from .model import LGB_PARAMS, HAS_LGB

try:                                             # pragma: no cover
    import lightgbm as lgb
except ImportError:                              # pragma: no cover
    lgb = None

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------------------------------
# Cible
# --------------------------------------------------------------------------

def forward_label(df: pd.DataFrame, horizon: int = 32,
                  band_atr: float = 0.0, atr_n: int = 14) -> pd.Series:
    """Cible binaire : le prix sera-t-il plus haut dans `horizon` barres ?

    `band_atr` cree une zone morte de +/- band x ATR autour du prix actuel.
    Avec 0 la cible est la direction brute. Avec une bande non nulle, les
    mouvements trop petits pour couvrir les couts sont EXCLUS (NaN) au lieu
    d'etre comptes comme des hausses ou des baisses : le modele n'apprend
    alors que sur des mouvements exploitables, ce qui est une question plus
    honnete quand l'objectif est de trader.

    Une variation EXACTEMENT nulle est traitee comme indefinie (NaN), jamais
    comme une baisse. Ce detail n'en est pas un : les exports Dukascopy
    contiennent 19 % de bougies plates (marche ferme, aucun tick) et 10 % de
    variations a 8 h rigoureusement nulles. Avec `label = fwd > 0`, ces cas
    comptent comme des baisses, et un modele apprend alors a RECONNAITRE LE
    MARCHE FERME — ou « pas de hausse » est vrai par construction. Le score
    obtenu est excellent et ne vaut rien. C'est exactement ce qui produisait
    un Brier Skill Score de +0,08 sur 2013-2020 contre -0,01 sur 2022-2026,
    dont le fichier MT5 ne contient, lui, que 0,02 % de bougies plates.
    """
    c = df["close"]
    fwd = c.shift(-horizon) - c
    if band_atr <= 0:
        y = pd.Series(np.nan, index=df.index)
        y[fwd > 0] = 1.0
        y[fwd < 0] = 0.0
        return y.where(fwd.notna())
    seuil = band_atr * atr(df, atr_n)
    y = pd.Series(np.nan, index=df.index)
    y[fwd > seuil] = 1.0
    y[fwd < -seuil] = 0.0
    return y.where(fwd.notna())


def tradable_mask(df: pd.DataFrame, horizon: int = 32) -> pd.Series:
    """Barres ou le marche cote reellement.

    Une bougie `high == low` signifie qu'aucun tick n'est arrive : marche
    ferme, jour ferie, ou trou dans les donnees. On ne peut ni y entrer ni en
    tirer une prevision.

    Le critere est STRICTEMENT CAUSAL — il ne regarde que la barre courante.
    Il serait tentant d'exclure aussi les barres dont la fenetre future est
    majoritairement plate, mais ce serait filtrer les echantillons d'apres le
    futur : une fuite, discrete mais reelle, qui embellirait le score en
    retirant justement les cas ou il ne se passe rien. Ces cas sont deja
    neutralises proprement en amont, par `forward_label`, qui rend indefinie
    toute variation exactement nulle.
    """
    return df["high"] > df["low"]


# --------------------------------------------------------------------------
# Metriques de qualite d'une probabilite
# --------------------------------------------------------------------------

def brier_skill_score(y: np.ndarray, p: np.ndarray) -> dict:
    """Brier, et surtout le gain FACE AU TAUX DE BASE.

    Le score de Brier seul se lit mal : sur une cible a 51/49, predire 0.51
    en permanence donne deja ~0.2499. Le BSS ramene ca a une echelle
    interpretable — 0 = ne fait pas mieux que le taux de base, 1 = parfait,
    negatif = fait activement pire que de ne rien savoir.
    """
    base = float(y.mean())
    bs = float(np.mean((p - y) ** 2))
    bs_ref = float(np.mean((base - y) ** 2))
    return {
        "taux_de_base": round(base, 4),
        "brier": round(bs, 5),
        "brier_reference": round(bs_ref, 5),
        "bss": round(1 - bs / bs_ref if bs_ref > 0 else np.nan, 5),
    }


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Table de fiabilite : ce que le modele annonce vs ce qui arrive.

    C'est la lecture la plus directe de la question « puis-je faire confiance
    a ce pourcentage ? ». Une colonne `annonce` proche de `observe` ligne a
    ligne = probabilite calibree. Un ecart systematique = le chiffre ment,
    meme si le modele trie correctement.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() < 20:
            continue
        rows.append({
            "tranche": f"{bins[b]:.0%}-{bins[b + 1]:.0%}",
            "n": int(m.sum()),
            "annonce": round(float(p[m].mean()), 4),
            "observe": round(float(y[m].mean()), 4),
            "ecart": round(float(p[m].mean() - y[m].mean()), 4),
        })
    return pd.DataFrame(rows)


def edge_requis(cost_points: float = 14.0, move_points: float = 290.0) -> dict:
    """Probabilite minimale pour qu'un pari directionnel soit rentable.

    Sur un pari symetrique gagnant/perdant `move`, l'esperance vaut
    `p*move - (1-p)*move - cost`, donc le seuil est `0.5 + cost/(2*move)`.

    Defauts : cout ~14 points (6 de spread median XAUUSD + 8 de slippage,
    hypotheses du reste du projet) et mouvement de 290 points = 2.90 $ =
    l'ATR(14) median M15 mesure dans SCALPING.md §2.
    """
    seuil = 0.5 + cost_points / (2 * move_points)
    return {
        "cout_points": cost_points,
        "mouvement_points": move_points,
        "proba_minimale": round(seuil, 4),
        "edge_minimal_pct": round(100 * (seuil - 0.5), 3),
    }


# --------------------------------------------------------------------------
# Walk-forward purge, au niveau de la barre
# --------------------------------------------------------------------------

def _fit(X, y, model: str):
    if model == "lgb" and HAS_LGB:
        m = lgb.LGBMClassifier(**LGB_PARAMS)
        m.fit(X, y)
        return ("lgb", None, m)
    sc = StandardScaler().fit(X)
    m = LogisticRegression(max_iter=2000, C=0.1)
    m.fit(sc.transform(X), y)
    return ("lin", sc, m)


def _proba(fitted, X):
    kind, sc, m = fitted
    return m.predict_proba(sc.transform(X) if sc is not None else X)[:, 1]


def walk_forward_proba(df: pd.DataFrame, horizon: int = 32, band_atr: float = 0.0,
                       n_folds: int = 6, stride: int | None = None,
                       model: str = "lgb", calibrate: bool = True,
                       min_train: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Probabilites hors echantillon + importance des features.

    Renvoie `(resultats, importances)` ou `resultats` porte la probabilite
    brute, la probabilite calibree et la verite terrain, pour chaque
    echantillon de test.

    La calibration isotonique est ajustee sur le DERNIER TIERS du segment
    d'entrainement de chaque pli, jamais sur le test. Calibrer sur le test
    serait une fuite — et une fuite particulierement seduisante, puisqu'elle
    embellit exactement la metrique qu'on cherche a montrer.
    """
    stride = horizon if stride is None else stride

    X_all = build_features(df)
    y_all = forward_label(df, horizon=horizon, band_atr=band_atr)

    # Une feature indisponible sur tout un jeu de donnees ne doit pas eliminer
    # le jeu de donnees. Les exports Dukascopy n'ont pas de volume, donc
    # `volume_z` y est NaN a 100 % : exiger toutes les features rejetait
    # l'integralite de 2013-2020 et de 2021, c'est-a-dire precisement les
    # regimes qui servent a valider. On retire la colonne, on ne retire pas
    # les annees.
    manquantes = list(X_all.columns[X_all.isna().mean() > 0.5])
    if manquantes:
        X_all = X_all.drop(columns=manquantes)

    vivant = tradable_mask(df, horizon=horizon)
    if model == "lgb" and HAS_LGB:
        # LightGBM gere nativement les valeurs manquantes (il apprend de quel
        # cote du split les envoyer). Aucune imputation : imputer par la
        # moyenne du jeu complet serait une fuite du futur.
        ok = y_all.notna() & vivant & X_all.notna().any(axis=1)
    else:
        ok = y_all.notna() & vivant & X_all.notna().all(axis=1)
    pos = np.flatnonzero(ok.to_numpy())
    pos = pos[::stride]                      # cibles disjointes
    if len(pos) < min_train * 2:
        raise ValueError(f"trop peu d'echantillons disjoints ({len(pos)})")

    X = X_all.iloc[pos]
    y = y_all.iloc[pos].to_numpy(dtype=int)
    Xv = X.to_numpy(dtype=float)
    cols = list(X.columns)

    # purge : en nombre d'echantillons, `horizon` barres valent `horizon/stride`
    purge = max(1, int(np.ceil(horizon / stride)))

    out_p, out_c, out_y, out_t = [], [], [], []
    importances = np.zeros(len(cols))
    n_fits = 0
    bounds = np.linspace(0, len(pos), n_folds + 2, dtype=int)[1:]

    for f in range(len(bounds) - 1):
        te0, te1 = bounds[f], bounds[f + 1]
        tr_end = te0 - purge                 # embargo entre train et test
        if tr_end < min_train or len(set(y[:tr_end])) < 2:
            continue

        if calibrate:
            cut = int(tr_end * 2 / 3)
            fit_end, cal0, cal1 = cut, cut + purge, tr_end
            if cal1 - cal0 < 100 or len(set(y[:fit_end])) < 2:
                fit_end, cal0, cal1 = tr_end, None, None
        else:
            fit_end, cal0, cal1 = tr_end, None, None

        fitted = _fit(Xv[:fit_end], y[:fit_end], model)
        n_fits += 1
        if fitted[0] == "lgb":
            importances += fitted[2].feature_importances_

        p_te = _proba(fitted, Xv[te0:te1])
        if cal0 is not None:
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(_proba(fitted, Xv[cal0:cal1]), y[cal0:cal1])
            c_te = iso.predict(p_te)
        else:
            c_te = p_te

        out_p.append(p_te); out_c.append(c_te)
        out_y.append(y[te0:te1]); out_t.append(X.index[te0:te1])

    if not out_p:
        raise ValueError("aucun pli exploitable")

    res = pd.DataFrame({
        "p_brut": np.concatenate(out_p),
        "p_calibre": np.concatenate(out_c),
        "y": np.concatenate(out_y),
    }, index=pd.DatetimeIndex(np.concatenate(out_t), name="time"))

    imp = pd.DataFrame({"feature": cols,
                        "importance": importances / max(n_fits, 1)})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    res.attrs["features_retirees"] = manquantes
    return res, imp
