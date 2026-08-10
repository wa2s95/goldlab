"""Le resolveur rapide doit etre STRICTEMENT equivalent a la reference.

`resolve_fast` n'existe que pour la vitesse. S'il diverge de
`apply_triple_barrier`, tous les balayages mentent — et ils mentent en silence,
puisque la reference n'est jamais relancee pendant un balayage. D'ou ce test,
etendu a toutes les strategies du registre : chacune produit une geometrie de
barrieres differente et donc des cas limites differents.
"""
import numpy as np
import pytest

from goldlab.data import synthetic_gold
from goldlab.labeling import apply_triple_barrier
from goldlab.research import apply_barriers, resolve_fast, summarize
from goldlab.strategies import REGISTRY, get_strategy

NAMES = sorted(REGISTRY)


@pytest.fixture(scope="module")
def df():
    return synthetic_gold(n_bars=20_000, seed=1)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("max_bars", [8, 32, 192])
def test_resolve_fast_equivaut_a_la_reference(name, df, max_bars):
    ev = get_strategy(name)(df, exit_model="fib_cap", sl_cap_atr=3.0, rr=2.0)
    ref = apply_triple_barrier(df, ev, max_bars=max_bars)
    fast = resolve_fast(df, ev, max_bars=max_bars)

    assert (ref["reason"].to_numpy() == fast["reason"].to_numpy()).all(), \
        f"{name} (max_bars={max_bars}) : motif de sortie different"
    assert (ref["i_exit"].to_numpy() == fast["i_exit"].to_numpy()).all(), \
        f"{name} (max_bars={max_bars}) : barre de sortie differente"
    ecart = float(np.abs(ref["R"].to_numpy() - fast["R"].to_numpy()).max())
    assert ecart < 1e-9, f"{name} (max_bars={max_bars}) : ecart max sur R = {ecart:.2e}"


@pytest.mark.parametrize("name", NAMES)
def test_apply_barriers_reproduit_la_generation_directe(name, df):
    """Repositionner les barrieres == les avoir demandees a la generation.

    C'est l'hypothese qui rend le balayage rapide legitime. Si elle est fausse,
    le classement du balayage ne correspond a rien de ce qu'on executerait.
    """
    base = get_strategy(name)(df, exit_model="fib")
    for model, kw in (("fib", {}),
                      ("atr", {"sl_atr": 1.5}),
                      ("fib_cap", {"sl_cap_atr": 2.0})):
        direct = get_strategy(name)(df, exit_model=model, rr=2.5, **kw)
        via = apply_barriers(base, model, rr=2.5,
                             sl_atr=kw.get("sl_atr", np.nan),
                             sl_cap_atr=kw.get("sl_cap_atr", np.nan))
        assert via.index.equals(direct.index), f"{name}/{model} : entrees differentes"
        for col in ("risk", "sl", "tp"):
            assert np.allclose(via[col].to_numpy(), direct[col].to_numpy()), \
                f"{name}/{model} : la colonne {col} differe de la generation directe"


@pytest.mark.parametrize("name", NAMES)
def test_time_stop_borne_la_detention(name, df):
    ev = get_strategy(name)(df)
    court = resolve_fast(df, ev, max_bars=16)
    long_ = resolve_fast(df, ev, max_bars=192)
    assert (court["hold_bars"] <= long_["hold_bars"]).all(), \
        f"{name} : un time-stop plus court allonge un trade"
    assert court["hold_bars"].max() <= 16, f"{name} : time-stop non applique"


def test_summarize_refuse_les_petits_echantillons(df):
    ev = get_strategy("donchian")(df)
    res = summarize(resolve_fast(df, ev.head(5), max_bars=32))
    assert res == {"n": 5}, "summarize doit refuser de resumer 5 trades"


# --- non-regression : collision de noms entre parametres et metriques -------

def test_relire_une_ligne_de_grille_redonne_les_memes_trades(df):
    """Une ligne de la grille doit se reevaluer a l'identique.

    Deux bugs reels sont couverts ici, tous deux SILENCIEUX — ils produisaient
    des chiffres parfaitement plausibles pour une configuration qui n'avait
    jamais ete selectionnee.

    1. `summarize()` renvoie une cle `n` (nombre de trades) qui ecrasait le
       parametre d'entree `n` de `donchian` (longueur du canal). Les configs
       « figees sur train puis mesurees hors echantillon » n'etaient donc pas
       celles choisies. D'ou le prefixe `p_` sur les parametres d'entree.

    2. Des que des familles aux parametres differents cohabitent dans la
       grille, les cases absentes valent NaN et pandas promeut les colonnes en
       float64 : `p_n` revient a 96.0, que `rolling()` refuse. Ce bug ne se
       declenche QUE sur un balayage multi-familles — la premiere version de
       ce test ne balayait que `donchian` et `meanrev`, qui definissent tous
       deux `n`, donc la colonne restait en int64 et le test passait par
       accident. Il porte desormais sur le registre complet.
    """
    import research_entries as re

    grid = re.sweep(df, sorted(re.ENTRY_GRIDS), train_end=None,
                    spread=25.0, verbose=False)
    assert not grid.empty
    assert grid["strategy"].nunique() >= 3, "il faut plusieurs familles pour ce test"

    for name in sorted(re.ENTRY_GRIDS):
        sub = grid[grid["strategy"] == name]
        if sub.empty:
            continue
        for _, row in sub.sample(min(3, len(sub)), random_state=0).iterrows():
            d = row.to_dict()
            params = re.entry_params(d)
            assert params, f"{name} : parametres d'entree perdus"
            for k, v in params.items():
                assert not (isinstance(v, float) and float(v).is_integer()), (
                    f"{name} : {k}={v!r} reste un flottant, rolling() le refusera")
            if "n" in params:
                assert params["n"] in (24, 48, 96), (
                    f"{name} : n={params['n']} — collision avec le nombre de trades")

            relu = re.evaluate(df, d, spread=25.0,
                               segments={"tout": (None, None)}).iloc[0]
            assert int(relu["n"]) == int(d["n"]), (
                f"{name} : la relecture donne {int(relu['n'])} trades "
                f"contre {int(d['n'])} au balayage")
            assert relu["exp_R"] == pytest.approx(d["exp_R"], abs=1e-9)
