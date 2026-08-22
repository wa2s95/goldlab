"""Tests anti-fuite appliques a TOUTES les strategies du registre.

Ces tests sont parametres sur `REGISTRY` : ajouter une strategie dans
`goldlab/strategies.py` la soumet automatiquement a l'ensemble des garde-fous,
sans toucher a ce fichier. C'est volontaire — un garde-fou qu'il faut penser a
brancher finit toujours par ne pas l'etre.

Si l'un de ces tests casse, tout backtest de la strategie concernee est
invalide. Ne jamais les desactiver.
"""
import numpy as np
import pandas as pd
import pytest

from goldlab.data import synthetic_gold
from goldlab.labeling import apply_triple_barrier
from goldlab.strategies import REGISTRY, get_strategy, place_barriers

NAMES = sorted(REGISTRY)
SCHEMA = ["i_entry", "side", "entry", "sl", "tp", "risk", "atr_entry"]


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=20_000, seed=1)


@pytest.fixture(scope="module")
def events(df):
    """Signaux de chaque strategie, calcules une fois pour tout le module."""
    return {name: get_strategy(name)(df) for name in NAMES}


# --- contrat de schema -----------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_schema_commun(name, events):
    ev = events[name]
    assert not ev.empty, f"{name} ne produit aucun signal sur 20k barres"
    for col in SCHEMA:
        assert col in ev.columns, f"{name} : colonne manquante {col}"
    assert set(ev["side"].unique()) <= {-1, 1}, f"{name} : side hors {{-1,+1}}"
    assert isinstance(ev.index, pd.DatetimeIndex), f"{name} : index non temporel"
    assert ev.index.is_monotonic_increasing, f"{name} : evenements non tries"


@pytest.mark.parametrize("name", NAMES)
def test_les_deux_sens_sont_representes(name, events):
    """Une strategie qui ne prend qu'un sens capte la derive, pas un signal."""
    sides = set(events[name]["side"].unique())
    assert sides == {-1, 1}, f"{name} ne genere que le sens {sides}"


# --- causalite -------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_signaux_ne_dependent_pas_du_futur(name, df):
    """LE test central : tronquer l'historique ne change pas le passe.

    Si `strat(df[:cut])` differe de `strat(df)` sur les evenements anterieurs a
    `cut`, la strategie utilise de l'information future. C'est la fuite qui
    transforme n'importe quelle idee perdante en backtest spectaculaire.
    """
    cut = 15_000
    strat = get_strategy(name)
    full = strat(df)
    trunc = strat(df.iloc[:cut])

    full = full[full["i_entry"] < cut - 200]      # marge : bord de troncature
    trunc = trunc[trunc["i_entry"] < cut - 200]

    assert len(full) == len(trunc), (
        f"{name} : {len(full)} signaux sur l'historique complet contre "
        f"{len(trunc)} sur l'historique tronque — fuite du futur")
    assert full.index.equals(trunc.index), f"{name} : dates d'entree modifiees"
    for col in SCHEMA:
        assert np.allclose(full[col].to_numpy(dtype=float),
                           trunc[col].to_numpy(dtype=float), equal_nan=True), \
            f"{name} : la colonne {col} change quand on tronque le futur"


@pytest.mark.parametrize("name", NAMES)
def test_signal_disponible_des_la_cloture_de_sa_barre(name, df, events):
    """LE test de production, symetrique du precedent.

    Le test anti-fuite verifie qu'on ne voit pas TROP loin. Celui-ci verifie
    qu'on voit ASSEZ loin : un signal date de la barre i doit exister des que
    l'historique s'arrete a i, sans une seule barre de plus. Sinon le backtest
    montre des trades que le live ne prendra jamais.

    C'est exactement le defaut qui a rendu le bot muet : `generate_signals`
    s'arretait a l'avant-derniere barre, alors que `live.run_iteration` ne
    retient que les signaux dates de la DERNIERE barre close. Aucun test ne
    regardait cette borne, aucune erreur n'etait levee — le journal
    n'imprimait plus que des battements de coeur.
    """
    strat = get_strategy(name)
    derniers = events[name].tail(5)
    assert len(derniers), f"{name} : aucun signal a verifier"

    for t, e in derniers.iterrows():
        i = int(e["i_entry"])
        temps_reel = strat(df.iloc[:i + 1])           # i devient la derniere barre close
        assert not temps_reel.empty and temps_reel.index[-1] == t, (
            f"{name} : le signal du {t} (barre {i}) n'apparait pas quand "
            f"l'historique s'arrete a cette barre — invisible en live")


@pytest.mark.parametrize("name", NAMES)
def test_entree_sur_la_derniere_barre_non_resolue(name, df, events):
    """Une entree sans lendemain n'est pas un trade : les deux resolveurs
    l'ecartent, au lieu de la solder a son propre prix d'entree."""
    from goldlab.research import resolve_fast

    ev = events[name]
    derniere = ev.iloc[[-1]].copy()
    derniere["i_entry"] = len(df) - 1                  # posee sur la derniere barre
    assert apply_triple_barrier(df, derniere).empty
    assert resolve_fast(df, derniere, max_bars=32).empty


@pytest.mark.parametrize("name", NAMES)
def test_entree_au_close_de_la_barre_de_decision(name, df, events):
    """L'entree doit valoir le close de `i_entry`, ni l'open ni la barre d'apres."""
    ev = events[name]
    close = df["close"].to_numpy()
    i = ev["i_entry"].to_numpy(dtype=int)
    assert np.allclose(ev["entry"].to_numpy(dtype=float), close[i]), \
        f"{name} : le prix d'entree n'est pas le close de la barre de decision"
    assert (df.index[i] == ev.index).all(), f"{name} : t_entry incoherent avec i_entry"


@pytest.mark.parametrize("name", NAMES)
def test_sortie_strictement_apres_entree(name, df, events):
    ev = apply_triple_barrier(df, events[name])
    assert (ev["i_exit"] > ev["i_entry"]).all(), f"{name} : trade cloture avant ouverture"
    assert (pd.DatetimeIndex(ev["t1"]) > ev.index).all()


# --- coherence des barrieres ----------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_barrieres_du_bon_cote(name, events):
    ev = events[name]
    side = ev["side"].to_numpy(dtype=float)
    assert ((ev["entry"] - ev["sl"]) * side > 0).all(), f"{name} : SL du mauvais cote"
    assert ((ev["tp"] - ev["entry"]) * side > 0).all(), f"{name} : TP du mauvais cote"
    assert (ev["risk"] > 0).all(), f"{name} : risque nul ou negatif"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rr", [1.5, 3.0])
def test_rr_respecte(name, df, rr):
    ev = get_strategy(name)(df, rr=rr)
    side = ev["side"].to_numpy(dtype=float)
    dist_tp = (ev["tp"] - ev["entry"]) * side
    dist_sl = (ev["entry"] - ev["sl"]) * side
    assert np.allclose(dist_tp, rr * dist_sl), f"{name} : RR={rr} non respecte"


@pytest.mark.parametrize("name", NAMES)
def test_le_modele_de_sortie_ne_change_pas_les_entrees(name, df):
    """Recalibrer les barrieres ne doit pas modifier la decision d'entrer.

    Meme garantie que `tests/test_exits.py` pour la strategie Fibonacci,
    etendue a tout le registre. C'est ce qui rend legitime de balayer les
    parametres de sortie sans re-justifier les entrees a chaque fois.
    """
    strat = get_strategy(name)
    ref = strat(df, exit_model="fib")
    for kwargs in ({"exit_model": "atr", "sl_atr": 1.5},
                   {"exit_model": "fib_cap", "sl_cap_atr": 2.0}):
        autre = strat(df, **kwargs)
        assert len(autre) == len(ref), f"{name} {kwargs} : nombre d'entrees change"
        assert autre.index.equals(ref.index), f"{name} {kwargs} : dates changees"
        for col in ("i_entry", "side", "entry"):
            assert np.allclose(autre[col].to_numpy(dtype=float),
                               ref[col].to_numpy(dtype=float)), \
                f"{name} {kwargs} : la colonne {col} change"


@pytest.mark.parametrize("name", NAMES)
def test_plafond_atr_borne_le_risque(name, df):
    """`fib_cap` ne peut que resserrer un stop, jamais l'elargir."""
    cap = 2.0
    libre = get_strategy(name)(df, exit_model="fib")
    borne = get_strategy(name)(df, exit_model="fib_cap", sl_cap_atr=cap)
    assert (borne["risk"].to_numpy() <= libre["risk"].to_numpy() + 1e-9).all(), \
        f"{name} : le plafond a elargi un stop"
    assert (borne["risk"] <= cap * borne["atr_entry"] + 1e-9).all(), \
        f"{name} : plafond ATR non respecte"


@pytest.mark.parametrize("name", NAMES)
def test_couts_penalisent_toujours(name, df, events):
    ev = events[name]
    cher = apply_triple_barrier(df, ev, spread_points=80, slippage_points=40)
    pas_cher = apply_triple_barrier(df, ev, spread_points=10, slippage_points=2)
    assert cher["R"].mean() < pas_cher["R"].mean(), \
        f"{name} : augmenter les couts ameliore le resultat — backtest faux"


@pytest.mark.parametrize("name", NAMES)
def test_pas_de_signal_en_double_sur_la_meme_barre(name, events):
    """Un meme instant ne doit pas produire deux fois le meme setup."""
    ev = events[name]
    doublons = ev.groupby(["i_entry", "side"]).size()
    assert (doublons == 1).all(), f"{name} : setup duplique sur une meme barre"


# --- socle partage ---------------------------------------------------------

def test_exit_model_inconnu_leve():
    with pytest.raises(ValueError, match="exit_model inconnu"):
        place_barriers(2000.0, 1, 5.0, 1990.0, exit_model="martingale")


def test_strategie_inconnue_leve():
    with pytest.raises(ValueError, match="strategie inconnue"):
        get_strategy("saint_graal")


def test_setup_degenere_rejete_quel_que_soit_le_modele():
    """Entree collee a son stop : rejetee par les trois modeles a l'identique."""
    for model in ("fib", "atr", "fib_cap"):
        assert place_barriers(2000.0, 1, 5.0, 1999.9, exit_model=model) is None


def test_sans_stop_geometrique_on_retombe_sur_l_atr():
    risk, sl, tp = place_barriers(2000.0, 1, 5.0, None, exit_model="fib_cap",
                                  sl_atr=1.2, rr=2.0)
    assert risk == pytest.approx(6.0)
    assert sl == pytest.approx(1994.0)
    assert tp == pytest.approx(2012.0)


# --- entree dans la zone (option issue de l'audit) -------------------------

def test_entry_in_zone_est_desactive_par_defaut(df):
    """Le defaut ne doit RIEN changer : c'est une option de mesure, pas un reglage.

    La regle 4 de CLAUDE.md interdit d'adopter une configuration qui n'a pas
    ete choisie sur train puis mesuree ailleurs. L'option existe pour rendre
    cette mesure possible, elle n'est pas une recommandation.
    """
    from goldlab.strategy import generate_signals
    kw = dict(k=3.0, fib_hi=0.786, rr=3.0, exit_model="fib_cap", sl_cap_atr=3.0)
    assert generate_signals(df, **kw).index.equals(
        generate_signals(df, entry_in_zone=False, **kw).index)


def test_entry_in_zone_ramene_les_entrees_dans_la_zone(df):
    """Sans l'option, le contact est teste sur la MECHE et l'entree au CLOSE.

    La bougie de confirmation etant haussiere, son close est en haut de la
    bougie : une mèche qui pique la zone et remonte donne une entree bien moins
    profonde que les 50 % annonces.
    """
    from goldlab.strategy import generate_signals
    kw = dict(k=3.0, fib_hi=0.786, rr=3.0, exit_model="fib_cap", sl_cap_atr=3.0)
    large = generate_signals(df, **kw)
    stricte = generate_signals(df, entry_in_zone=True, **kw)

    def hors(e):
        return ((e["fib_depth"] < 0.50 - 1e-9) | (e["fib_depth"] > 0.786 + 1e-9)).mean()

    assert hors(large) > 0.2, "le defaut historique laisse entrer hors zone"
    assert hors(stricte) < 0.01, f"{hors(stricte):.1%} d'entrees encore hors zone"
    assert stricte["fib_depth"].median() > large["fib_depth"].median()
    assert len(stricte) < len(large)


def test_entry_in_zone_decale_l_entree_autant_qu_il_la_filtre(df):
    """Ce n'est PAS un filtre pur, et c'est important pour l'interpreter.

    Quand le close sort de la zone, le setup n'est pas abandonne : on continue
    d'attendre dans la zone, exactement comme `confirm_wait=True`. Une partie
    des entrees est donc simplement DECALEE plus tard dans le meme setup, a un
    horodatage que le defaut ne produisait pas. Mesure sur XAUUSD M15
    2022-2026 (config de production) : sur 1 655 entrees, 990 gardent leur
    horodatage et 665 sont decalees.

    Consequence : on ne peut pas conclure en comparant les deux sur les seules
    entrees communes — c'est une autre strategie, pas un sous-ensemble.
    """
    from goldlab.strategy import generate_signals
    kw = dict(k=3.0, fib_hi=0.786, rr=3.0, exit_model="fib_cap", sl_cap_atr=3.0)
    large = generate_signals(df, **kw)
    stricte = generate_signals(df, entry_in_zone=True, **kw)
    decalees = (~stricte.index.isin(large.index)).sum()
    assert decalees > 0, ("l'option se comporte comme un filtre pur : la boucle "
                          "d'attente n'a pas ete conservee")


def test_entry_in_zone_traverse_le_registre(df):
    """La strategie `fib` du registre doit relayer l'option, pas l'avaler dans **kw."""
    import inspect
    from goldlab.strategies import get_strategy
    assert "entry_in_zone" in inspect.signature(get_strategy("fib")).parameters, \
        "build_strategy_kwargs valide les noms contre cette signature"
    a = get_strategy("fib")(df, k=3.0, fib_hi=0.786, rr=3.0, entry_in_zone=True)
    b = get_strategy("fib")(df, k=3.0, fib_hi=0.786, rr=3.0)
    assert len(a) < len(b)
