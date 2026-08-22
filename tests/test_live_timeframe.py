"""Live multi-echelle : la barre de decision doit etre TERMINEE.

Le risque propre au H4 n'est pas la fuite du futur mais l'inverse : decider
sur une bougie encore EN COURS. A 14h05, les M15 closes s'arretent a 14h00 et
produisent une bougie H4 « 12h00 » a moitie remplie. Un signal calcule dessus
peut disparaitre une fois la bougie finie, et il ne correspond a rien dans le
backtest — qui, lui, ne voit que des bougies completes.
"""
import argparse
from datetime import datetime, timezone

import pandas as pd
import pytest

from goldlab.data import resample_ohlc, synthetic_gold
from goldlab.live import (LiveConfig, M15_SECONDS, _next_bar_close,
                          aggregate_closed, build_strategy_kwargs)


@pytest.fixture(scope="module")
def df15():
    return synthetic_gold(n_bars=5_000, seed=11)


# --- cadence -------------------------------------------------------------

@pytest.mark.parametrize("tf,attendu", [("M15", 900), ("H1", 3600), ("H4", 14400)])
def test_duree_de_barre(tf, attendu):
    assert LiveConfig(timeframe=tf).bar_seconds == attendu


def test_reveil_sur_la_bonne_frontiere():
    now = datetime(2026, 8, 10, 14, 5, tzinfo=timezone.utc)
    assert _next_bar_close(now, 900).strftime("%H:%M") == "14:15"
    assert _next_bar_close(now, 3600).strftime("%H:%M") == "15:00"
    assert _next_bar_close(now, 14400).strftime("%H:%M") == "16:00"


def test_le_time_stop_compte_en_barres_de_decision():
    """32 barres, ce n'est pas la meme duree selon l'echelle.

    Confondre les deux ferait tenir une position H4 pendant 32 x 4 h = 5 jours
    la ou le backtest la soldait en 8 h, ou l'inverse.
    """
    m15 = LiveConfig(timeframe="M15", max_hold_bars=32)
    h4 = LiveConfig(timeframe="H4", max_hold_bars=6)
    assert m15.max_hold_bars * m15.bar_seconds == 8 * 3600
    assert h4.max_hold_bars * h4.bar_seconds == 24 * 3600


# --- agregation ----------------------------------------------------------

def test_la_bougie_en_cours_est_ecartee(df15):
    """LE test central de ce module."""
    # on se place juste apres une cloture M15 au milieu d'une periode H4
    dernier_m15 = df15.index[-1]
    server_now = dernier_m15 + pd.Timedelta(minutes=15)

    out = aggregate_closed(df15, "H4", server_now)
    assert not out.empty
    fin_derniere = out.index[-1] + pd.Timedelta(hours=4)
    assert fin_derniere <= server_now, (
        f"bougie H4 {out.index[-1]} retenue alors qu'elle se termine a "
        f"{fin_derniere}, apres server_now={server_now}")


def test_agregation_identique_a_celle_du_backtest(df15):
    """Live et backtest doivent utiliser la MEME fonction d'agregation.

    Si le live demandait des bougies H4 directement au broker, leurs bornes
    dependraient de son fuseau serveur et pourraient ne pas coincider avec
    celles du backtest — les deux ne mesureraient plus la meme strategie.
    """
    server_now = df15.index[-1] + pd.Timedelta(days=1)   # tout est cloture
    live = aggregate_closed(df15, "H4", server_now)
    backtest = resample_ohlc(df15, "H4")
    comm = live.index
    for col in ("open", "high", "low", "close"):
        assert (live[col].to_numpy() == backtest.loc[comm, col].to_numpy()).all(), \
            f"colonne {col} differente entre live et backtest"


def test_m15_reste_inchange(df15):
    """En M15 l'agregation doit etre l'identite — aucune regression."""
    out = aggregate_closed(df15, "M15", df15.index[-1])
    assert out is df15


# --- validation des parametres de strategie ------------------------------

def _args(**kw):
    base = dict(rr=3.0, exit_model="fib_cap", sl_atr=1.0, sl_cap_atr=3.0,
                k=3.0, fib_hi=0.786, strat_param=[], confirm="none",
                confirm_strict=False, rsi_band=55.0, macd_mode="slope",
                entry_in_zone=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_parametres_de_strategie_convertis(df15):
    kw = build_strategy_kwargs("donchian", _args(strat_param=["n=48", "min_adx=20"]))
    assert kw["n"] == 48 and isinstance(kw["n"], int)
    assert kw["min_adx"] == 20
    assert kw["rr"] == 3.0


def test_parametre_mal_orthographie_refuse(df15):
    """Un nom inconnu doit ARRETER le bot, pas etre ignore en silence.

    Sinon il tournerait sur la valeur par defaut en croyant appliquer la
    valeur demandee, sans que rien ne l'indique dans le journal.
    """
    with pytest.raises(SystemExit, match="inconnu"):
        build_strategy_kwargs("donchian", _args(strat_param=["nn=48"]))


def test_parametre_non_numerique_refuse():
    with pytest.raises(SystemExit, match="n'est pas un nombre"):
        build_strategy_kwargs("donchian", _args(strat_param=["n=beaucoup"]))


def test_format_sans_egal_refuse():
    with pytest.raises(SystemExit, match="NOM=VALEUR"):
        build_strategy_kwargs("donchian", _args(strat_param=["n48"]))


def test_fib_conserve_ses_parametres_historiques():
    kw = build_strategy_kwargs("fib", _args())
    assert kw["k"] == 3.0 and kw["fib_hi"] == 0.786
    assert kw["confirm"] == "none", "la confirmation d'elan ne doit pas s'activer seule"


def test_confirm_strict_devient_confirm_wait_false():
    """Le CLI parle en 'strict', la strategie en 'attente' : l'inversion doit
    etre faite une seule fois, ici, et pas dans deux endroits qui divergeront."""
    assert build_strategy_kwargs("fib", _args(confirm_strict=True))["confirm_wait"] is False
    assert build_strategy_kwargs("fib", _args(confirm_strict=False))["confirm_wait"] is True


def test_la_strategie_choisie_produit_des_signaux(df15):
    """Bout en bout, hors MT5 : agregation -> strategie -> evenements."""
    from goldlab.strategies import get_strategy
    h4 = aggregate_closed(df15, "H4", df15.index[-1] + pd.Timedelta(days=1))
    kw = build_strategy_kwargs("donchian", _args(strat_param=["n=48", "min_adx=0"]))
    ev = get_strategy("donchian")(h4, **kw)
    assert not ev.empty, "aucun signal donchian sur l'historique H4 de test"
    assert set(ev["side"].unique()) <= {-1, 1}
    dist_sl = (ev["entry"] - ev["sl"]) * ev["side"]
    assert (dist_sl > 0).all()
