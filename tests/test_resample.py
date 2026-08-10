"""Le reechantillonnage doit conserver l'information, pas la deformer.

Une erreur d'agregation est particulierement vicieuse : elle ne casse rien,
elle produit des bougies plausibles, et tous les resultats en aval sont faux.
Un decalage d'index d'une seule bougie (`label="right"` au lieu de `"left"`)
suffit par exemple a faire entrer la strategie une bougie trop tard partout.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.data import TIMEFRAMES, resample_ohlc, synthetic_gold


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=20_000, seed=5)


@pytest.mark.parametrize("tf", ["M30", "H1", "H4"])
def test_agregation_correcte(tf, df):
    """high = max des high, low = min des low, open = premier, close = dernier."""
    out = resample_ohlc(df, tf)
    k = TIMEFRAMES[tf] // 15
    # on verifie les 200 premieres bougies agregees contre la source
    for t, row in out.head(200).iterrows():
        src = df.loc[t:t + pd.Timedelta(minutes=TIMEFRAMES[tf] - 1)]
        if src.empty:
            continue
        assert row["open"] == src["open"].iloc[0], f"{tf} : open incorrect en {t}"
        assert row["close"] == src["close"].iloc[-1], f"{tf} : close incorrect en {t}"
        assert row["high"] == src["high"].max(), f"{tf} : high incorrect en {t}"
        assert row["low"] == src["low"].min(), f"{tf} : low incorrect en {t}"
        assert len(src) <= k


@pytest.mark.parametrize("tf", ["M30", "H1", "H4"])
def test_horodatage_au_debut_de_la_bougie(tf, df):
    """L'index doit etre le DEBUT de la bougie, comme MT5 et Dukascopy.

    Avec le defaut de pandas (`label="right"`), tout l'index glisse d'une
    bougie et la strategie prend ses decisions avec un cran d'avance — une
    fuite du futur qui ne dit pas son nom.
    """
    out = resample_ohlc(df, tf)
    pas = TIMEFRAMES[tf]
    assert (out.index.minute % pas == 0).all() if pas < 60 else True
    # le premier close agrege doit exister dans la fenetre qui SUIT l'horodatage
    t0 = out.index[0]
    fen = df.loc[t0:t0 + pd.Timedelta(minutes=pas - 1)]
    assert out["close"].iloc[0] == fen["close"].iloc[-1]
    assert out.index[0] >= df.index[0], "une bougie agregee precede la source"


@pytest.mark.parametrize("tf", ["M30", "H1", "H4"])
def test_pas_de_bougie_vide(tf, df):
    """Aucune bougie plate fabriquee par le calendrier (week-ends)."""
    out = resample_ohlc(df, tf)
    assert out["close"].notna().all(), f"{tf} : bougie sans close"
    assert (out["high"] >= out["low"]).all(), f"{tf} : high < low"
    plates = (out["high"] == out["low"]).mean()
    assert plates < 0.01, f"{tf} : {plates:.1%} de bougies plates fabriquees"


@pytest.mark.parametrize("tf", ["M30", "H1", "H4"])
def test_reechantillonnage_est_causal(tf, df):
    """Tronquer le futur ne change pas les bougies passees."""
    cut = 15_000
    complet = resample_ohlc(df, tf)
    tronque = resample_ohlc(df.iloc[:cut], tf)
    # on ignore la derniere bougie du tronque, potentiellement incomplete
    comm = tronque.index[:-1]
    a = complet.loc[comm]
    b = tronque.loc[comm]
    for col in ("open", "high", "low", "close"):
        assert np.allclose(a[col].to_numpy(), b[col].to_numpy()), \
            f"{tf} : la colonne {col} change quand on tronque le futur"


@pytest.mark.parametrize("tf", ["H1", "H4"])
def test_atr_croit_avec_l_echelle(tf, df):
    """Le fondement meme de la piste H1/H4 : l'ATR doit croitre en ~sqrt(T).

    Si ce test casse, l'argument « monter d'echelle divise le cout/risque »
    ne tient plus et il faut arreter d'explorer cette direction.
    """
    from goldlab.features import atr
    a15 = atr(df, 14).median()
    a_tf = atr(resample_ohlc(df, tf), 14).median()
    ratio_attendu = np.sqrt(TIMEFRAMES[tf] / 15)
    assert a_tf > a15, f"{tf} : l'ATR ne croit pas avec l'echelle"
    # tolerance large : sqrt(T) est une approximation, pas une loi exacte
    assert 0.5 * ratio_attendu < a_tf / a15 < 2.0 * ratio_attendu, (
        f"{tf} : ATR x{a_tf / a15:.2f} contre ~x{ratio_attendu:.2f} attendu")


def test_timeframe_inconnu_leve(df):
    with pytest.raises(ValueError, match="timeframe inconnu"):
        resample_ohlc(df, "H3")


def test_volume_agrege_par_somme(df):
    out = resample_ohlc(df, "H1")
    t0 = out.index[0]
    src = df.loc[t0:t0 + pd.Timedelta(minutes=59)]
    assert out["volume"].iloc[0] == pytest.approx(src["volume"].sum())
