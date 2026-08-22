"""Filtre calendrier macro : dates, fuseaux, fenetres.

Le risque de ce module n'est pas de planter, c'est de bloquer les MAUVAISES
barres sans que rien ne le signale — un filtre decale d'une heure a l'air de
fonctionner (il bloque bien 0,4 % des barres) tout en laissant passer
exactement les bougies qu'il devait ecarter. Ces tests verrouillent donc les
conversions, pas seulement les types.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from goldlab.macro import (BROKER_TZ, blocked_mask, event_times, filter_events,
                           is_blocked, nfp_dates, to_data_tz)

VIDE = "data/aucun_calendrier.csv"          # fichier absent : NFP seul


# --- dates ----------------------------------------------------------------

def test_nfp_est_le_premier_vendredi():
    d = nfp_dates(date(2026, 1, 1), date(2026, 12, 31))
    assert len(d) == 12
    assert d[0] == date(2026, 1, 2)          # 1er janvier 2026 = jeudi
    assert d[7] == date(2026, 8, 7)
    assert all(x.weekday() == 4 and x.day <= 7 for x in d)


def test_premier_du_mois_vendredi_compte_pour_lui_meme():
    """2021-01-01 est un vendredi : le premier vendredi, c'est ce jour-la."""
    assert nfp_dates(date(2021, 1, 1), date(2021, 1, 31)) == [date(2021, 1, 1)]


def test_bornes_inclusives():
    assert nfp_dates(date(2026, 8, 7), date(2026, 8, 7)) == [date(2026, 8, 7)]
    assert nfp_dates(date(2026, 8, 8), date(2026, 8, 31)) == []


# --- fuseaux --------------------------------------------------------------

def test_le_dst_americain_est_suivi():
    """8h30 New York, ce n'est pas la meme heure UTC en janvier et en juillet.

    Coder l'annonce en UTC fixe serait faux la moitie de l'annee — et le
    filtre bloquerait alors une bougie calme une heure a cote.
    """
    ev = event_times(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31"),
                     kinds=("nfp",), calendar_path=VIDE)
    utc = pd.DatetimeIndex(ev["utc"])
    hiver = utc[utc.month == 1][0]
    ete = utc[utc.month == 7][0]
    assert (hiver.hour, hiver.minute) == (13, 30)     # EST = UTC-5
    assert (ete.hour, ete.minute) == (12, 30)         # EDT = UTC-4


def test_conversion_vers_le_referentiel_des_bougies():
    """Meme instant, deux referentiels de donnees, deux horodatages naifs."""
    ev = event_times(pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-31"),
                     kinds=("nfp",), calendar_path=VIDE)
    en_utc = to_data_tz(ev["utc"], "UTC")
    chez_le_broker = to_data_tz(ev["utc"], BROKER_TZ)
    assert en_utc[0].hour == 12 and en_utc[0].minute == 30
    assert chez_le_broker[0].hour == 15                # EEST = UTC+3 en juillet
    assert chez_le_broker[0].tz is None, "l'index des bougies est naif"


def test_fuseau_faux_bloque_d_autres_barres():
    """Garde-fou du garde-fou : si le fuseau n'avait aucun effet, le module
    ne prouverait rien."""
    idx = pd.date_range("2026-07-01", "2026-07-31", freq="15min")
    juste = blocked_mask(idx, BROKER_TZ, calendar_path=VIDE)
    faux = blocked_mask(idx, "UTC", calendar_path=VIDE)
    assert juste.sum() == faux.sum() > 0
    assert not np.array_equal(juste, faux)


# --- fenetres -------------------------------------------------------------

@pytest.fixture
def index_juillet():
    return pd.date_range("2026-07-01", "2026-07-31", freq="15min")


def test_la_fenetre_encadre_l_annonce(index_juillet):
    """NFP du 3 juillet 2026, 8h30 NY = 15h30 heure broker (EEST)."""
    m = pd.Series(blocked_mask(index_juillet, BROKER_TZ, 30, 30, calendar_path=VIDE),
                  index=index_juillet)
    assert m["2026-07-03 15:30"]
    assert m["2026-07-03 15:00"], "la fenetre doit commencer AVANT l'annonce"
    assert m["2026-07-03 16:00"]
    assert not m["2026-07-03 14:45"]
    assert not m["2026-07-03 16:15"]


def test_fenetre_asymetrique(index_juillet):
    m = pd.Series(blocked_mask(index_juillet, BROKER_TZ, 60, 0, calendar_path=VIDE),
                  index=index_juillet)
    assert m["2026-07-03 14:30"] and m["2026-07-03 15:30"]
    assert not m["2026-07-03 15:45"]


def test_seules_les_entrees_en_fenetre_disparaissent(index_juillet):
    ev = pd.DataFrame(
        {"side": [1, -1], "i_entry": [0, 1]},
        index=pd.DatetimeIndex(["2026-07-03 15:30", "2026-07-03 18:00"]))
    reste = filter_events(ev, index_juillet, BROKER_TZ, before_min=30, after_min=30,
                          calendar_path=VIDE)
    assert list(reste.index) == [pd.Timestamp("2026-07-03 18:00")]


def test_is_blocked_nomme_l_annonce():
    assert is_blocked(pd.Timestamp("2026-07-03 15:30"), BROKER_TZ,
                      calendar_path=VIDE) == "nfp"
    assert is_blocked(pd.Timestamp("2026-07-03 18:00"), BROKER_TZ,
                      calendar_path=VIDE) is None


def test_fomc_lu_depuis_le_calendrier():
    """Le CSV livre porte les dates FOMC ; 14h00 NY = 21h00 broker en ete."""
    quand = pd.Timestamp("2026-07-29 21:00")
    assert is_blocked(quand, BROKER_TZ) == "fomc"
    assert is_blocked(quand, BROKER_TZ, calendar_path=VIDE) is None


def test_calendrier_absent_ne_leve_pas():
    """Un fichier manquant degrade le filtre au NFP seul, il ne l'arrete pas."""
    idx = pd.date_range("2026-07-01", "2026-07-31", freq="15min")
    assert blocked_mask(idx, BROKER_TZ, calendar_path=VIDE).sum() > 0


def test_index_vide():
    assert blocked_mask(pd.DatetimeIndex([]), BROKER_TZ).sum() == 0


# --- integration live -----------------------------------------------------

def test_le_garde_fou_live_nomme_la_fenetre():
    """Le motif doit etre lisible dans le journal : « refuse » ne suffit pas."""
    from goldlab.live import LiveConfig, _guard_reason

    cfg = LiveConfig(macro_filter=True, macro_calendar=VIDE)
    etat = {"cum_R": 0.0}
    dedans = _guard_reason(cfg, etat, 0, pd.Timestamp("2026-07-03 15:30"))
    dehors = _guard_reason(cfg, etat, 0, pd.Timestamp("2026-07-03 18:00"))
    assert dedans is not None and "nfp" in dedans
    assert dehors is None


def test_le_filtre_live_se_desactive():
    from goldlab.live import LiveConfig, _guard_reason

    cfg = LiveConfig(macro_filter=False, macro_calendar=VIDE)
    assert _guard_reason(cfg, {"cum_R": 0.0}, 0, pd.Timestamp("2026-07-03 15:30")) is None


def test_position_ouverte_prime_sur_la_fenetre():
    """Ordre des garde-fous : le motif le plus structurant d'abord, sinon le
    journal dirait « fenetre macro » pour un signal qui de toute facon
    n'aurait pas ete pris."""
    from goldlab.live import LiveConfig, _guard_reason

    cfg = LiveConfig(macro_filter=True, macro_calendar=VIDE)
    r = _guard_reason(cfg, {"cum_R": 0.0}, 1, pd.Timestamp("2026-07-03 15:30"))
    assert "position(s) deja ouverte(s)" in r


# --- instant de decision (correctif d'audit) ------------------------------

def test_le_filtre_teste_la_cloture_et_non_l_ouverture(index_juillet):
    """LE test du correctif : l'index d'une bougie est son OUVERTURE.

    La strategie decide et entre a la CLOTURE. Filtrer sur `t_entry` testait
    donc une fenetre decalee d'une barre entiere par rapport a ce que
    `live._guard_reason` interroge (`is_blocked(server_now)`). NFP du 3 juillet
    2026 a 15h30 broker, fenetre 15h00-16h00 : la barre qui OUVRE a 16h00 se
    decide a 16h15, hors fenetre — le backtest la bloquait quand meme.
    """
    ev = pd.DataFrame({"side": [1], "i_entry": [0]},
                      index=pd.DatetimeIndex(["2026-07-03 16:00"]))
    reste = filter_events(ev, index_juillet, BROKER_TZ, before_min=30, after_min=30,
                          calendar_path=VIDE)
    assert len(reste) == 1, "entree decidee a 16h15, soit 45 min apres l'annonce"
    # et le live est bien d'accord avec cette lecture
    assert is_blocked(pd.Timestamp("2026-07-03 16:15"), BROKER_TZ,
                      calendar_path=VIDE) is None


def test_une_entree_qui_se_decide_dans_la_fenetre_est_bien_ecartee(index_juillet):
    """Le miroir du precedent : la barre qui OUVRE a 14h45 se decide a 15h00."""
    ev = pd.DataFrame({"side": [1], "i_entry": [0]},
                      index=pd.DatetimeIndex(["2026-07-03 14:45"]))
    reste = filter_events(ev, index_juillet, BROKER_TZ, before_min=30, after_min=30,
                          calendar_path=VIDE)
    assert reste.empty, "decidee a 15h00, soit le debut exact de la fenetre"


def test_la_duree_de_barre_est_deduite_de_l_index():
    """En H4 le decalage vaut 4 h, pas 15 min : le deduire evite de le passer."""
    idx = pd.date_range("2026-07-01", "2026-07-31", freq="4h")
    ev = pd.DataFrame({"side": [1], "i_entry": [0]},
                      index=pd.DatetimeIndex(["2026-07-03 12:00"]))   # decide a 16h00
    assert filter_events(ev, idx, BROKER_TZ, before_min=30, after_min=30,
                         calendar_path=VIDE).empty
    # la meme entree, lue avec une barre de 15 min, se decide a 12h15 : hors fenetre
    assert len(filter_events(ev, idx, BROKER_TZ, bar=pd.Timedelta(minutes=15),
                             before_min=30, after_min=30, calendar_path=VIDE)) == 1
