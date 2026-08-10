"""Tests des modeles de sortie et des garde-fous d'execution.

Complementaires aux tests anti-fuite : ici on verifie que changer le
placement des barrieres ne change PAS les decisions d'entree, et que les
correctifs de live.py (normalisation des prix, time-stop) font ce qu'ils
annoncent.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.data import synthetic_gold
from goldlab.features import atr
from goldlab.labeling import apply_triple_barrier
from goldlab.live import _epoch_seconds, normalize_price, spread_ratio
from goldlab.strategy import generate_signals


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=20_000, seed=1)


ENTREE = ["i_entry", "side", "entry"]


def test_le_modele_de_sortie_ne_change_pas_les_entrees(df):
    """Le sens et le moment des trades doivent etre strictement identiques.

    C'est la garantie demandee : on recalibre les barrieres, on ne touche pas
    a la logique de decision.
    """
    ref = generate_signals(df, k=3.0, fib_hi=0.786, exit_model="fib")
    for kwargs in ({"exit_model": "atr", "sl_atr": 1.5},
                   {"exit_model": "fib_cap", "sl_cap_atr": 2.0}):
        autre = generate_signals(df, k=3.0, fib_hi=0.786, **kwargs)
        assert len(autre) == len(ref), f"{kwargs} change le nombre d'entrees"
        assert autre.index.equals(ref.index), f"{kwargs} change les dates d'entree"
        for col in ENTREE:
            assert np.allclose(autre[col].to_numpy(), ref[col].to_numpy()), \
                f"{kwargs} change la colonne {col}"


def test_stop_atr_proportionnel_a_la_volatilite(df):
    for mult in (0.5, 1.0, 2.0):
        ev = generate_signals(df, exit_model="atr", sl_atr=mult)
        ratio = ev["risk"] / ev["atr_entry"]
        assert np.allclose(ratio, mult), "le stop ATR ne vaut pas sl_atr x ATR"


def test_fib_cap_borne_le_risque_sans_l_augmenter(df):
    """Le plafond doit couper la queue, jamais elargir un stop deja serre."""
    cap = 2.0
    libre = generate_signals(df, k=3.0, fib_hi=0.786, exit_model="fib")
    borne = generate_signals(df, k=3.0, fib_hi=0.786, exit_model="fib_cap", sl_cap_atr=cap)
    assert (borne["risk"] <= libre["risk"] + 1e-9).all(), "le plafond a elargi un stop"
    assert (borne["risk"] <= cap * borne["atr_entry"] + 1e-9).all(), "plafond non respecte"
    assert (borne["risk"] < libre["risk"] - 1e-9).any(), "le plafond n'a rien coupe"


def test_rr_respecte_quel_que_soit_le_modele(df):
    for kwargs in ({"exit_model": "fib"}, {"exit_model": "atr", "sl_atr": 1.0},
                   {"exit_model": "fib_cap", "sl_cap_atr": 2.0}):
        ev = generate_signals(df, rr=3.0, **kwargs)
        dist_tp = (ev["tp"] - ev["entry"]) * ev["side"]
        dist_sl = (ev["entry"] - ev["sl"]) * ev["side"]
        assert (dist_sl > 0).all(), f"{kwargs} : SL du mauvais cote"
        assert (dist_tp > 0).all(), f"{kwargs} : TP du mauvais cote"
        assert np.allclose(dist_tp, 3.0 * dist_sl), f"{kwargs} : RR non respecte"


def test_exit_model_inconnu_leve(df):
    with pytest.raises(ValueError, match="exit_model inconnu"):
        generate_signals(df, exit_model="martingale")


def test_time_stop_raccourcit_bien_la_detention(df):
    """max_bars plus court ne peut que reduire la duree de detention."""
    ev = generate_signals(df, k=3.0, fib_hi=0.786, exit_model="fib_cap", sl_cap_atr=3.0)
    long_ = apply_triple_barrier(df, ev, max_bars=192)
    court = apply_triple_barrier(df, ev, max_bars=32)
    hold_long = long_["i_exit"] - long_["i_entry"]
    hold_court = court["i_exit"] - court["i_entry"]
    assert (hold_court <= hold_long).all(), "un time-stop plus court allonge un trade"
    assert hold_court.max() <= 32, "le time-stop n'est pas applique"


def test_triple_barriere_ne_duplique_pas_les_lignes(df):
    """Deux setups peuvent entrer sur la meme bougie : index duplique.

    Un join() sur index duplique produirait un produit cartesien et
    recopierait le resultat d'un trade sur l'autre.
    """
    ev = generate_signals(df, k=2.0)
    res = apply_triple_barrier(df, ev)
    assert len(res) == len(ev), "apply_triple_barrier a change le nombre de trades"
    assert (res["i_entry"].to_numpy() == ev["i_entry"].to_numpy()).all()


# --- garde-fous d'execution ------------------------------------------------

class FauxSymbole:
    """Specification minimale d'un XAUUSD chez un broker typique."""
    trade_tick_size = 0.01
    point = 0.01
    digits = 2


class FauxTick:
    def __init__(self, bid, ask):
        self.bid, self.ask = bid, ask


def test_normalisation_des_prix():
    """Les SL/TP calcules en flottant doivent tomber sur le pas de cotation.

    C'est la cause la plus probable des 85 rejets 10016 du journal live.
    """
    info = FauxSymbole()
    assert normalize_price(info, 4012.3219999999997) == 4012.32
    assert normalize_price(info, 4081.22064) == 4081.22
    assert normalize_price(info, 4154.162920000001) == 4154.16
    p = normalize_price(info, 3997.7941599999986)
    assert p == round(p, info.digits)


def test_filtre_de_spread():
    tick = FauxTick(bid=4000.00, ask=4000.30)      # 30 points de spread
    assert spread_ratio(tick, risk=10.0) == pytest.approx(0.03)   # accepte
    assert spread_ratio(tick, risk=1.0) == pytest.approx(0.30)    # refuse
    assert spread_ratio(tick, risk=0.0) == float("inf")


def test_epoch_sans_derive_de_fuseau():
    """L'age d'une position se calcule en temps serveur, sans conversion UTC."""
    for brut in (1_750_000_000, 1_781_234_567):
        assert _epoch_seconds(pd.Timestamp(brut, unit="s")) == brut
