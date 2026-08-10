"""Le juge doit etre calibre, sinon tout le reste ne vaut rien.

Ces tests ne portent pas sur une strategie mais sur les TESTS eux-memes. Un
framework qui declare significatif le meilleur de 200 tirages de bruit pur est
un framework qui validera n'importe quelle idee perdante. On verifie donc
empiriquement le taux de faux positifs.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.backtest import deflated_pvalue, deflated_sharpe


def _meilleur_de_n_bruits(rng, n_trials: int, T: int = 1200):
    """Simule un balayage sur des donnees SANS aucun avantage exploitable."""
    trials = rng.normal(0, 1, (n_trials, T))
    srs = trials.mean(1) / trials.std(1, ddof=1)
    return pd.Series(trials[srs.argmax()]), srs


def test_le_t_test_brut_est_inutilisable_apres_un_balayage():
    """Temoin negatif : ignorer le data snooping donne ~100% de faux positifs.

    Ce test documente POURQUOI la regle 4 de CLAUDE.md existe. S'il venait a
    echouer, c'est que le simulateur ne simule plus un balayage.
    """
    rng = np.random.default_rng(7)
    faux_positifs = sum(
        deflated_pvalue(_meilleur_de_n_bruits(rng, 200)[0], n_trials=1)["p_value"] < 0.05
        for _ in range(40))
    assert faux_positifs >= 36, (
        "le t-test brut devrait se tromper presque toujours apres un balayage ; "
        f"seulement {faux_positifs}/40 ici")


@pytest.mark.parametrize("methode", ["sidak", "dsr"])
def test_les_corrections_controlent_les_faux_positifs(methode):
    """Sur du bruit pur, une correction calibree crie au loup <= ~10% du temps."""
    rng = np.random.default_rng(99)
    n = 0
    for _ in range(60):
        best, srs = _meilleur_de_n_bruits(rng, 200)
        if methode == "sidak":
            n += bool(deflated_pvalue(best, n_trials=200)["significatif_5pct"])
        else:
            n += bool(deflated_sharpe(best, sr_trials=srs)["significatif_5pct"])
    assert n <= 9, f"{methode} : {n}/60 faux positifs sur du bruit pur"


def test_dsr_penalise_moins_quand_les_essais_sont_correles():
    """Le point qui distingue le DSR de Sidak.

    960 configurations qui ne different que d'un cran de RR ne sont pas 960
    paris independants. Sidak les compte comme tels et ecrase la p-value ;
    le DSR mesure leur dispersion reelle et allege le handicap en consequence.
    """
    rng = np.random.default_rng(3)
    R = pd.Series(rng.normal(0.10, 1.0, 3000))       # avantage franc
    sr = R.mean() / R.std(ddof=1)

    disperses = rng.normal(0, 0.05, 800)             # essais tres varies
    correles = rng.normal(sr, 0.002, 800)            # essais quasi identiques

    d_disp = deflated_sharpe(R, sr_trials=disperses)["seuil_hasard_SR0"]
    d_corr = deflated_sharpe(R, sr_trials=correles)["seuil_hasard_SR0"]
    assert d_corr < d_disp, "le handicap devrait etre plus faible si les essais se ressemblent"
    assert deflated_sharpe(R, sr_trials=correles)["dsr"] > 0.95


def test_dsr_refuse_les_echantillons_trop_courts():
    assert np.isnan(deflated_sharpe(pd.Series(np.zeros(10)))["dsr"])


def test_dsr_penalise_les_queues_epaisses():
    """A Sharpe egal, une distribution a grosses pertes rares doit noter moins.

    C'est le profil « vend des options » : beaucoup de petits gains, quelques
    pertes massives. Le t-test le trouve excellent ; il ne l'est pas.
    """
    rng = np.random.default_rng(11)
    T = 2000
    sain = rng.normal(0.05, 1.0, T)
    # meme moyenne et meme ecart-type, mais asymetrie negative marquee
    toxique = rng.standard_t(3, T)
    toxique = -np.abs(toxique) ** 1.5 * np.sign(rng.normal(0, 1, T)) - 0.3 * rng.standard_t(3, T)
    toxique = (toxique - toxique.mean()) / toxique.std() * sain.std() + sain.mean()

    a = deflated_sharpe(pd.Series(sain))
    b = deflated_sharpe(pd.Series(toxique))
    assert abs(a["sharpe_par_trade"] - b["sharpe_par_trade"]) < 1e-6, \
        "les deux series doivent avoir le meme Sharpe pour que la comparaison ait un sens"
    assert b["dsr"] < a["dsr"], "le DSR ignore la forme de la distribution"
