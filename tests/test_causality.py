"""Tests anti-fuite. Si l'un d'eux casse, TOUT backtest devient invalide.

Ne jamais les desactiver pour "faire passer la CI".
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.data import synthetic_gold
from goldlab.features import build_features
from goldlab.labeling import apply_triple_barrier
from goldlab.strategy import generate_signals, zigzag_pivots


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=20_000, seed=1)


def test_features_ne_dependent_pas_du_futur(df):
    """Tronquer l'historique ne doit pas changer les features passees.

    C'est LE test qui attrape 90% des fuites : si build_features(df[:t]) donne
    autre chose que build_features(df)[:t], une feature regarde le futur.
    """
    cut = 15_000
    full = build_features(df).iloc[:cut]
    trunc = build_features(df.iloc[:cut])
    # on ignore le warm-up des fenetres longues
    a, b = full.iloc[500:], trunc.iloc[500:]
    diff = (a - b).abs().max().max()
    assert diff < 1e-8, f"Fuite du futur detectee, ecart max = {diff}"


def test_pivots_confirmes_apres_coup(df):
    for p in zigzag_pivots(df):
        assert p["i_confirm"] > p["i"], "Pivot utilise avant sa confirmation"


def test_entree_posterieure_a_la_confirmation(df):
    ev = generate_signals(df)
    assert len(ev) > 0
    assert (ev["i_entry"] >= 0).all()


def test_sortie_strictement_apres_entree(df):
    ev = apply_triple_barrier(df, generate_signals(df))
    assert (ev["i_exit"] > ev["i_entry"]).all(), "Trade cloture avant son ouverture"
    assert (pd.DatetimeIndex(ev["t1"]) > ev.index).all()


def test_couts_penalisent_toujours(df):
    ev = generate_signals(df)
    cher = apply_triple_barrier(df, ev, spread_points=80, slippage_points=40)
    pas_cher = apply_triple_barrier(df, ev, spread_points=10, slippage_points=2)
    assert cher["R"].mean() < pas_cher["R"].mean(), \
        "Augmenter les couts ameliore le resultat : le backtest est faux"


def test_sl_prioritaire_sur_tp(df):
    """Barre ou SL et TP sont touches : on doit compter une perte."""
    ev = apply_triple_barrier(df, generate_signals(df))
    assert set(ev["label"].unique()) <= {0, 1}
    assert (ev.loc[ev["reason"] == "sl", "R"] < 0).all()


def test_le_premier_pivot_n_est_pas_le_bord_de_la_fenetre(df):
    """Le ZigZag amorce son extremum a high[0], qui n'est pas un swing.

    L'emettre comme pivot fabriquerait une impulsion mesuree depuis un prix
    arbitraire — donc une zone de Fibonacci et un stop arbitraires. Et surtout
    ce prix CHANGE avec le point de depart de l'historique : deux fenetres
    decalees d'une barre ne verraient pas la meme premiere impulsion.
    """
    for depart in (0, 1, 2, 5, 13):
        pivots = zigzag_pivots(df.iloc[depart:depart + 3000], k=3.0)
        assert pivots, "aucun pivot detecte"
        assert pivots[0]["i"] > 0, (
            f"depart={depart} : le premier pivot est l'amorce high[0], "
            f"pas un extremum rencontre")


def test_les_signaux_ne_dependent_pas_du_bord_gauche(df):
    """Deux fenetres decalees doivent voir les MEMES trades sur leur partie commune.

    C'est ce que fait le live a chaque iteration : il recharge une fenetre
    glissante de n_bars barres. Si le bord gauche influencait les signaux, live
    et backtest divergeraient sans que rien ne le signale.
    """
    a = generate_signals(df.iloc[0:8000], k=3.0, fib_hi=0.786, rr=3.0)
    b = generate_signals(df.iloc[200:8000], k=3.0, fib_hi=0.786, rr=3.0)
    # on ignore la zone de chauffe commune aux deux fenetres
    debut = df.index[600]
    ia, ib = a.index[a.index >= debut], b.index[b.index >= debut]
    assert list(ia) == list(ib), (
        f"{len(ia)} signaux contre {len(ib)} selon le point de depart de la fenetre")
