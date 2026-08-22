"""Garde-fous d'execution corriges par l'audit du bot.

Chaque test de ce module verrouille un defaut qui ne levait AUCUNE erreur et
qui n'apparaissait dans aucun journal. C'est leur point commun, et c'est la
raison d'etre du fichier : un bug bruyant se corrige tout seul a la premiere
execution, un bug silencieux survit des mois. Ceux corriges ici avaient
tous survecu a une campagne de paper-trading complete de deux mois et demi.
"""
from datetime import datetime, timezone

import pandas as pd
import pytest

from goldlab.live import (LiveConfig, M15_SECONDS, _guard_reason, _next_bar_close,
                          _to_mt5_utc, _epoch_seconds, compute_lot_size,
                          normalize_volume, server_offset_seconds)


# --- B1 : les reveils tombent sur une frontiere de bougie du BROKER --------

@pytest.mark.parametrize("saison,utc", [("hiver", "2026-01-15 12:00:00"),
                                        ("ete", "2026-07-15 12:00:00")])
@pytest.mark.parametrize("bar_seconds", [900, 3600, 14400])
def test_le_reveil_tombe_sur_une_frontiere_serveur(saison, utc, bar_seconds):
    """LE test central du correctif de cadence.

    Les bougies sont horodatees en heure serveur, donc leurs frontieres sont
    la. L'epoch UTC et l'epoch serveur different de 7200 s (hiver) ou 10800 s
    (ete) : divisibles par 900 et par 3600, donc M15 et H1 tombaient juste par
    accident — mais PAS par 14400. En H4 le bot se reveillait 2 a 3 h APRES la
    cloture de la bougie qu'il traitait.
    """
    now = pd.Timestamp(utc, tz="UTC").to_pydatetime()
    offset = server_offset_seconds(now, "Europe/Athens")
    reveil = _next_bar_close(now, bar_seconds, offset)

    heure_serveur = pd.Timestamp(reveil).tz_convert("Europe/Athens").tz_localize(None)
    assert (heure_serveur.value // 10**9) % bar_seconds == 0, (
        f"{saison} / {bar_seconds}s : reveil a {heure_serveur} cote serveur, "
        f"qui n'est pas une frontiere de bougie")


def test_le_reveil_est_toujours_dans_le_futur():
    now = datetime(2026, 8, 10, 14, 5, tzinfo=timezone.utc)
    for bar in (900, 3600, 14400):
        for offset in (0, 7200, 10800):
            assert _next_bar_close(now, bar, offset) > now


def test_decalage_serveur_suit_le_dst_europeen():
    hiver = pd.Timestamp("2026-01-15 12:00", tz="UTC").to_pydatetime()
    ete = pd.Timestamp("2026-07-15 12:00", tz="UTC").to_pydatetime()
    assert server_offset_seconds(hiver, "Europe/Athens") == 2 * 3600
    assert server_offset_seconds(ete, "Europe/Athens") == 3 * 3600


# --- B2 : une barre rattrapee ne doit pas partir au marche -----------------

def _etat_sain() -> dict:
    return {"day": "2026-08-22", "cum_R": 0.0, "processed_deal_tickets": []}


def test_une_barre_fraiche_passe_le_garde_fou():
    config = LiveConfig(macro_filter=False)
    assert _guard_reason(config, _etat_sain(), 0, bar_lag_s=3.0) is None


def test_une_barre_rattrapee_est_refusee_a_l_execution():
    """Le signal reste journalise, seul l'ordre est refuse.

    Une barre rattrapee vient d'un tick en retard (session calme, coupure
    quotidienne, jour ferie) : la journaliser garde le journal comparable au
    backtest, mais le prix a eu une barre entiere pour partir et l'ordre n'a
    plus de sens.
    """
    config = LiveConfig(macro_filter=False)
    raison = _guard_reason(config, _etat_sain(), 0, bar_lag_s=2.5 * M15_SECONDS)
    assert raison is not None and "rattrapee" in raison


def test_le_retard_se_compte_en_barres_de_decision():
    """30 min de retard, c'est enorme en M15 et negligeable en H4."""
    m15 = LiveConfig(timeframe="M15", macro_filter=False)
    h4 = LiveConfig(timeframe="H4", macro_filter=False)
    assert _guard_reason(m15, _etat_sain(), 0, bar_lag_s=1800) is not None
    assert _guard_reason(h4, _etat_sain(), 0, bar_lag_s=1800) is None


def test_le_controle_de_retard_se_desactive():
    config = LiveConfig(macro_filter=False, max_bar_lag_bars=0)
    assert _guard_reason(config, _etat_sain(), 0, bar_lag_s=10 * M15_SECONDS) is None


def test_la_position_ouverte_reste_prioritaire_sur_le_retard():
    """L'ordre des motifs compte : le plus specifique doit gagner."""
    config = LiveConfig(macro_filter=False)
    raison = _guard_reason(config, _etat_sain(), 1, bar_lag_s=10 * M15_SECONDS)
    assert "rattrapee" in raison, "un retard de 10 barres doit primer sur le comptage"


# --- B3 : les dates envoyees a MT5 ne doivent pas deriver de fuseau --------

@pytest.mark.parametrize("brut", [1_750_000_000, 1_787_356_800, 1_781_234_567])
def test_les_dates_mt5_conservent_l_epoch_serveur(brut):
    """Un datetime NAIF est reinterprete par MT5 dans le fuseau LOCAL.

    `history_deals_get` recevait minuit heure serveur en naif : la fenetre
    interrogee etait decalee du decalage local (2 h a Paris l'ete), et les
    deals des 2 dernieres heures devenaient invisibles pour la limite de perte
    journaliere.
    """
    ts = pd.Timestamp(brut, unit="s")
    converti = _to_mt5_utc(ts)
    assert converti.tzinfo is not None, "un naif serait reinterprete par MT5"
    assert int(converti.timestamp()) == brut == int(_epoch_seconds(ts))


def test_la_conversion_ne_depend_pas_du_fuseau_de_la_machine():
    """Deux instants a 24 h d'ecart doivent rester a 86 400 s d'ecart."""
    a, b = pd.Timestamp("2026-03-28 00:00"), pd.Timestamp("2026-03-29 00:00")
    assert _to_mt5_utc(b).timestamp() - _to_mt5_utc(a).timestamp() == 86_400


# --- D4 : ne jamais risquer plus que --risk-pct ---------------------------

class FauxSymboleVolume:
    volume_step, volume_min, volume_max = 0.01, 0.01, 50.0
    trade_tick_size, trade_tick_value = 0.01, 1.0


def test_le_volume_est_arrondi_vers_le_bas():
    """`round()` pouvait monter d'un demi-pas, soit +32 % de risque a 0,0151."""
    assert normalize_volume(0.01, 0.01, 100.0, 0.0151) == 0.01
    assert normalize_volume(0.01, 0.01, 100.0, 0.0199) == 0.01
    assert normalize_volume(0.01, 0.01, 100.0, 0.02) == 0.02


def test_le_flottant_ne_mange_pas_un_pas():
    """0.03 / 0.01 vaut 2.9999999996 : sans epsilon, floor() rendrait 0.02."""
    for lot in (0.03, 0.07, 0.29, 1.13):
        assert normalize_volume(0.01, 0.01, 100.0, lot) == pytest.approx(lot)


def test_un_lot_sous_le_minimum_est_refuse_et_non_remonte():
    """Remonter a volume_min revient a trader une taille que personne n'a choisie."""
    assert normalize_volume(0.01, 0.01, 100.0, 0.004) == 0.0
    assert normalize_volume(0.10, 0.10, 100.0, 0.05) == 0.0


def test_le_plafond_reste_actif():
    """Borner vers le bas ne peut jamais faire risquer plus que prevu."""
    assert normalize_volume(0.01, 0.01, 1.0, 5.0) == 1.0


def test_le_lot_respecte_le_risque_demande():
    info = FauxSymboleVolume()
    lot = compute_lot_size(info, balance=10_000, risk_pct=0.005, sl_distance=5.85)
    perte = 5.85 / info.trade_tick_size * info.trade_tick_value * lot
    assert perte <= 10_000 * 0.005 + 1e-9, "le lot arrondi risque plus que demande"


def test_un_solde_trop_petit_refuse_le_trade():
    """Plutot un trade refuse et journalise qu'un trade surdimensionne."""
    assert compute_lot_size(FauxSymboleVolume(), balance=50, risk_pct=0.005,
                            sl_distance=5.85) == 0.0


# --- D3 : le prix d'execution ne doit pas deriver du prix du signal --------

class _FauxMT5:
    """Juste assez de MetaTrader5 pour traverser place_order / _deal_risk_amount."""
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1

    def __init__(self, bid, ask, orders=(), balance=10_000.0):
        self._tick = type("T", (), {"bid": bid, "ask": ask})()
        self._orders = orders
        self._balance = balance
        self.envoye = []

    # -- symbole
    def symbol_info(self, _symbol):
        return type("S", (), {"trade_tick_size": 0.01, "point": 0.01, "digits": 2,
                              "trade_stops_level": 0, "filling_mode": 1,
                              "volume_step": 0.01, "volume_min": 0.01,
                              "volume_max": 50.0, "trade_tick_value": 1.0})()

    def symbol_info_tick(self, _symbol):
        return self._tick

    def account_info(self):
        return type("A", (), {"balance": self._balance})()

    # -- historique
    def history_orders_get(self, position=None):
        return self._orders

    # -- envoi
    def order_send(self, request):
        self.envoye.append(request)
        return type("R", (), {"retcode": 10009, "order": 1, "price": request["price"],
                              "comment": ""})()

    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    TRADE_RETCODE_DONE = 10009

    def last_error(self):
        return (0, "ok")


def _place(monkeypatch, faux, signal_entry, **cfg):
    from goldlab import live
    monkeypatch.setattr(live, "mt5", faux)
    config = LiveConfig(macro_filter=False, **cfg)
    return live.place_order(config, side=1, sl=3990.0, tp=4030.0,
                            signal_entry=signal_entry)


def test_un_remplissage_proche_du_signal_passe(monkeypatch):
    faux = _FauxMT5(bid=4000.00, ask=4000.06)          # risque ~10, derive ~0
    assert _place(monkeypatch, faux, signal_entry=4000.00)["status"] == "filled"


def test_un_remplissage_trop_loin_du_signal_est_refuse(monkeypatch):
    """place_order ne verifiait que « le prix est encore entre SL et TP ».

    C'est une tolerance de 1 R de chaque cote : un remplissage a 0,8 R du
    signal etait accepte, alors que le backtest facture 8 points de slippage,
    soit ~1,4 % de R au risque median.
    """
    faux = _FauxMT5(bid=4005.00, ask=4005.06)          # +5 $ sur un risque de ~15
    res = _place(monkeypatch, faux, signal_entry=4000.00)
    assert res["status"] == "rejected", res
    assert "signal" in res["reason"], res["reason"]
    assert not faux.envoye, "aucun ordre ne doit partir"


def test_le_controle_de_derive_se_desactive(monkeypatch):
    faux = _FauxMT5(bid=4005.00, ask=4005.06)
    assert _place(monkeypatch, faux, signal_entry=4000.00,
                  max_entry_drift=0)["status"] == "filled"


def test_sans_prix_de_signal_le_controle_ne_s_applique_pas(monkeypatch):
    """Retro-compatibilite : un appel a 4 arguments garde l'ancien comportement."""
    faux = _FauxMT5(bid=4005.00, ask=4005.06)
    assert _place(monkeypatch, faux, signal_entry=None)["status"] == "filled"


# --- B4 : le risque d'un deal se lit sur l'ordre d'OUVERTURE ---------------

def _ordre(ticket, time_setup, type_, sl, price_open=4000.0, volume=0.10):
    return type("O", (), {"ticket": ticket, "time_setup": time_setup, "type": type_,
                          "sl": sl, "price_open": price_open,
                          "volume_initial": volume})()


def test_le_risque_se_lit_sur_l_ordre_le_plus_ancien(monkeypatch):
    """L'ordre de CLOTURE porte le type OPPOSE, donc lui aussi dans (BUY, SELL).

    S'il etait choisi, `sl == 0` renvoyait None : le deal etait marque traite
    sans jamais incrementer cum_R, et la perte disparaissait de la limite de
    perte journaliere — une defaillance dans le mauvais sens.
    """
    from goldlab import live
    cloture = _ordre(99, time_setup=2_000, type_=1, sl=0.0)          # SELL, sans SL
    ouverture = _ordre(10, time_setup=1_000, type_=0, sl=3990.0)     # BUY, avec SL

    for ordre_liste in ([cloture, ouverture], [ouverture, cloture]):
        faux = _FauxMT5(bid=4000.0, ask=4000.06, orders=ordre_liste)
        monkeypatch.setattr(live, "mt5", faux)
        deal = type("D", (), {"position_id": 1, "symbol": "XAUUSD"})()
        risque = live._deal_risk_amount(deal)
        assert risque is not None, "l'ordre d'ouverture n'a pas ete retrouve"
        # 10 $ de distance / 0.01 de pas x 1.0 de valeur x 0.10 lot = 100
        assert risque == pytest.approx(100.0)


def test_sans_ordre_de_marche_le_risque_reste_inconnu(monkeypatch):
    from goldlab import live
    faux = _FauxMT5(bid=4000.0, ask=4000.06, orders=[])
    monkeypatch.setattr(live, "mt5", faux)
    deal = type("D", (), {"position_id": 1, "symbol": "XAUUSD"})()
    assert live._deal_risk_amount(deal) is None


# --- B2 : la barre sautee par un tick en retard doit etre RATTRAPEE --------

@pytest.fixture
def bougies():
    """20 000 barres M15 synthetiques — assez pour que la strategie signale."""
    from goldlab.data import synthetic_gold
    return synthetic_gold(n_bars=20_000, seed=1)


def _boucle(monkeypatch, bougies, tmp_path, arrets, progress):
    """Rejoue run_iteration a chaque `arret` (indice de la derniere barre close).

    Sauter un indice simule exactement ce que produit un tick en retard :
    fetch_history rejette la barre fraiche, et au reveil suivant `df.index[-1]`
    est deja la barre d'apres.
    """
    from goldlab import live
    journal = tmp_path / "j.jsonl"
    config = live.LiveConfig(live_orders=False, journal_path=str(journal),
                             n_bars=5_000, macro_filter=False)
    seen: set = set()
    for i in arrets:
        fenetre = bougies.iloc[max(0, i - 5_000 + 1): i + 1]
        monkeypatch.setattr(live, "current_server_time",
                            lambda _s, f=fenetre: f.index[-1] + pd.Timedelta(minutes=15))
        monkeypatch.setattr(live, "fetch_history", lambda *a, f=fenetre, **k: f)
        live.run_iteration(config, journal, tmp_path / "s.json", seen, progress)
    if not journal.exists():
        return []
    import json
    return [json.loads(l)["timestamp"] for l in
            journal.read_text(encoding="utf-8").splitlines() if l.strip()]


def _barres_a_signal(bougies, debut, fin):
    """Barres de [debut, fin] sur lesquelles la strategie signale en temps reel."""
    from goldlab.strategy import generate_signals
    ev = generate_signals(bougies, k=3.0, fib_hi=0.786, rr=3.0,
                          exit_model="fib_cap", sl_cap_atr=3.0)
    fenetre = bougies.index[debut:fin + 1]
    return [t for t in ev.index if t in set(fenetre)]


def test_une_barre_sautee_est_rattrapee(bougies, tmp_path, monkeypatch):
    """LE test du correctif. Sans lui, le signal de la barre sautee est perdu.

    Le scenario n'a rien d'exotique : il suffit que le dernier tick ait plus de
    close_margin_s (3 s) de retard a la cloture — session asiatique, coupure
    quotidienne, jour ferie. L'echec etait totalement silencieux, le battement
    de coeur affichant « pas de signal ».
    """
    n = len(bougies)                    # synthetic_gold retire les week-ends
    debut = n - 1_000
    attendus = _barres_a_signal(bougies, debut + 1, n - 1)
    assert attendus, "l'historique de test ne produit aucun signal a rattraper"

    # on amorce, puis on ne se reveille qu'une fois sur deux
    arrets = [debut] + list(range(debut + 2, n, 2))
    progress = {"last_bar": None}
    obtenus = _boucle(monkeypatch, bougies, tmp_path, arrets, progress)

    manquants = [t for t in attendus if t.isoformat() not in obtenus]
    assert not manquants, f"{len(manquants)} signal(s) perdu(s) : {manquants[:3]}"


def test_sans_progress_l_ancien_comportement_est_conserve(bougies, tmp_path, monkeypatch):
    """Retro-compatibilite : un appel sans `progress` ne rattrape rien."""
    n = len(bougies)
    debut = n - 1_000
    attendus = _barres_a_signal(bougies, debut + 1, n - 1)
    arrets = [debut] + list(range(debut + 2, n, 2))
    obtenus = _boucle(monkeypatch, bougies, tmp_path, arrets, None)
    assert len([t for t in attendus if t.isoformat() not in obtenus]) > 0, \
        "sans progress, des signaux DOIVENT etre perdus — sinon le test ne prouve rien"


def test_le_demarrage_ne_deverse_pas_l_historique(bougies, tmp_path, monkeypatch):
    """A la premiere iteration, `last_bar` vaut None : une seule barre au plus.

    C'est la contrainte que la borne `== df.index[-1]` protegeait, et qu'il ne
    fallait surtout pas perdre : un journal vide au demarrage aurait sinon fait
    passer TOUTE la fenetre de 5 000 barres pour du signal neuf.
    """
    progress = {"last_bar": None}
    dernier = len(bougies) - 1
    obtenus = _boucle(monkeypatch, bougies, tmp_path, [dernier], progress)
    assert len(obtenus) <= 1, f"{len(obtenus)} signaux deverses au demarrage"
    assert progress["last_bar"] == bougies.index[dernier]


def test_aucun_doublon_si_une_cloture_est_retraitee(bougies, tmp_path, monkeypatch):
    """Le meme reveil rejoue deux fois ne doit journaliser qu'une fois."""
    progress = {"last_bar": None}
    n = len(bougies)
    obtenus = _boucle(monkeypatch, bougies, tmp_path,
                      [n - 1_000] + [n - 1] * 3, progress)
    assert len(obtenus) == len(set(obtenus)), f"doublons : {obtenus}"
