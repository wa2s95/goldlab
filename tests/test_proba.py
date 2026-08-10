"""Tests de la probabilite directionnelle.

Le piege principal couvert ici n'est pas une fuite classique du futur, mais
une CIBLE MAL DEFINIE : compter une variation nulle comme une baisse. Sur des
donnees contenant du marche ferme, un modele apprend alors a reconnaitre le
marche ferme et obtient un excellent score sans rien predire du tout.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.data import synthetic_gold
from goldlab.proba import (brier_skill_score, edge_requis, forward_label,
                           reliability_table, tradable_mask,
                           walk_forward_proba)


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=60_000, seed=3)


def _avec_marche_ferme(df: pd.DataFrame, frac: float = 0.2) -> pd.DataFrame:
    """Reproduit le defaut des exports Dukascopy : des bougies plates."""
    d = df.copy()
    rng = np.random.default_rng(0)
    plat = rng.random(len(d)) < frac
    for col in ("open", "high", "low"):
        d.loc[plat, col] = d.loc[plat, "close"]
    return d


def test_variation_nulle_nest_pas_une_baisse(df):
    """Une variation exactement nulle doit etre indefinie, pas etiquetee 0."""
    d = df.copy()
    d.iloc[100:140, d.columns.get_loc("close")] = 2000.0     # prix fige
    y = forward_label(d, horizon=32)
    assert y.iloc[100:107].isna().all(), \
        "une variation nulle est comptee comme une baisse — le modele apprendra " \
        "a detecter le marche ferme au lieu de predire la direction"


def test_masque_tradable_exclut_les_bougies_plates(df):
    d = _avec_marche_ferme(df)
    m = tradable_mask(d)
    assert not m.all(), "aucune bougie plate detectee, le test ne teste rien"
    assert (d.loc[m, "high"] > d.loc[m, "low"]).all()


def test_masque_tradable_est_causal(df):
    """Le masque ne doit dependre que de la barre courante.

    Filtrer les echantillons d'apres la fenetre future est une fuite : elle
    retire justement les periodes ou il ne se passe rien, ce qui embellit le
    score sans qu'aucune information n'ait ete apprise.
    """
    d = _avec_marche_ferme(df)
    cut = 20_000
    complet = tradable_mask(d).iloc[:cut]
    tronque = tradable_mask(d.iloc[:cut])
    assert complet.equals(tronque), "le masque tradable regarde le futur"


def test_marche_ferme_ne_cree_pas_de_faux_pouvoir_predictif(df):
    """LE test central de ce module.

    Sur des donnees ou 20 % des bougies sont plates, le score ne doit pas
    exploser : le modele n'a rien appris de plus, seulement a reconnaitre des
    barres inertes. Si ce test casse, c'est que la cible ou le masque ont
    reintroduit le raccourci.
    """
    propre = walk_forward_proba(df, horizon=32, n_folds=4, min_train=200)[0]
    ferme = walk_forward_proba(_avec_marche_ferme(df), horizon=32, n_folds=4, min_train=200)[0]

    bss_propre = brier_skill_score(propre["y"].to_numpy(),
                                   propre["p_calibre"].to_numpy())["bss"]
    bss_ferme = brier_skill_score(ferme["y"].to_numpy(),
                                  ferme["p_calibre"].to_numpy())["bss"]
    assert bss_ferme < bss_propre + 0.05, (
        f"ajouter du marche ferme fait passer le BSS de {bss_propre:+.4f} a "
        f"{bss_ferme:+.4f} — le modele exploite les bougies plates")


def test_echantillons_disjoints(df):
    """Deux echantillons consecutifs doivent etre distants d'au moins l'horizon.

    Sans ca, 100 000 barres donnent l'illusion de 100 000 observations
    independantes alors qu'il y en a ~3 000 : tous les intervalles de
    confiance sont faux.
    """
    horizon = 32
    res, _ = walk_forward_proba(df, horizon=horizon, n_folds=4, min_train=200)
    ecarts = np.diff(res.index.to_numpy()).astype("timedelta64[m]").astype(int)
    assert ecarts.min() >= horizon * 15, \
        f"echantillons chevauchants : ecart minimal {ecarts.min()} min"


def test_brier_skill_score_nul_pour_le_taux_de_base():
    y = np.array([1] * 60 + [0] * 40)
    p = np.full(100, 0.6)
    assert brier_skill_score(y, p)["bss"] == pytest.approx(0.0, abs=1e-9)


def test_brier_skill_score_negatif_si_pire_que_le_taux_de_base():
    y = np.array([1] * 60 + [0] * 40)
    assert brier_skill_score(y, np.full(100, 0.2))["bss"] < 0


def test_table_de_fiabilite_detecte_un_modele_menteur():
    """Un modele qui annonce 90 % alors qu'il n'a raison que 50 % du temps."""
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.5).astype(int)
    p = np.full(2000, 0.9)
    tab = reliability_table(y, p)
    assert (tab["ecart"].abs() > 0.3).any(), "la table ne detecte pas le mensonge"


def test_seuil_de_rentabilite_depasse_50_pourcent():
    e = edge_requis(cost_points=14.0, move_points=290.0)
    assert e["proba_minimale"] > 0.5
    assert e["proba_minimale"] == pytest.approx(0.5 + 14 / (2 * 290), abs=1e-4)


def test_probabilites_dans_les_bornes(df):
    res, imp = walk_forward_proba(df, horizon=32, n_folds=4, min_train=200)
    for col in ("p_brut", "p_calibre"):
        assert res[col].between(0, 1).all(), f"{col} hors [0,1]"
    assert len(imp) > 0 and imp["importance"].iloc[0] >= imp["importance"].iloc[-1]
