"""La boucle live doit survivre a une panne de session MT5.

Le defaut corrige ici : `run()` n'attrapait rien. La premiere exception d'une
iteration — tick illisible, copy_rates en echec, terminal MT5 ferme ou
redemarre — remontait jusqu'a `main()`, qui imprimait « Garde-fou : ... » et
rendait 1. Le processus mourait. Sur une configuration a ~1 trade par semaine,
la mort du bot et l'absence de signal produisent la meme chose a l'ecran :
rien. Le bot pouvait donc etre eteint pendant des jours sans que ca se voie.
"""
import json
from pathlib import Path

import pytest

from goldlab.live import LiveConfig, _retry_delay, run


class _Panne(RuntimeError):
    """Ce que leve fetch_history quand copy_rates_from_pos echoue."""


def _config(tmp_path: Path) -> LiveConfig:
    return LiveConfig(timeframe="H4", live_orders=False,
                      journal_path=str(tmp_path / "j.jsonl"))


def _neutralise_attente(monkeypatch):
    monkeypatch.setattr("goldlab.live._sleep_until", lambda target: None)


# --- backoff -------------------------------------------------------------

def test_le_backoff_croit_puis_plafonne_a_une_barre():
    assert _retry_delay(1, 14400) == 5.0
    assert _retry_delay(2, 14400) == 10.0
    assert _retry_delay(3, 14400) == 20.0
    # jamais plus d'une barre : au-dela, la cadence normale reprend la main
    assert _retry_delay(50, 14400) == 14400.0
    assert _retry_delay(50, 900) == 900.0


# --- survie de la boucle -------------------------------------------------

def test_une_panne_ne_tue_pas_la_boucle(tmp_path, monkeypatch):
    """LE test central de ce module."""
    _neutralise_attente(monkeypatch)
    appels = {"n": 0}
    reconnexions = {"n": 0}

    def iteration(config, journal, state_path, seen, progress=None):
        appels["n"] += 1
        if appels["n"] <= 2:
            raise _Panne("copy_rates_from_pos a echoue : (-10004, 'No connection')")
        if appels["n"] >= 4:
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr("goldlab.live.run_iteration", iteration)
    monkeypatch.setattr("goldlab.live.reconnect",
                        lambda config: reconnexions.__setitem__("n", reconnexions["n"] + 1))

    with pytest.raises(KeyboardInterrupt):
        run(_config(tmp_path))

    assert appels["n"] == 4, "la boucle s'est arretee au lieu de reessayer"
    assert reconnexions["n"] == 2, "chaque panne doit declencher une reconnexion"


def test_les_incidents_sont_traces_hors_du_journal_de_signaux(tmp_path, monkeypatch):
    """Un incident ne doit PAS entrer dans le journal de signaux.

    `_load_seen_timestamps` et `compare_live_backtest.py` lisent chaque ligne
    du journal comme un signal : y ecrire une erreur fausserait la comparaison
    live/backtest, qui est la seule raison d'etre de ce bot.
    """
    _neutralise_attente(monkeypatch)
    appels = {"n": 0}

    def iteration(config, journal, state_path, seen, progress=None):
        appels["n"] += 1
        if appels["n"] == 1:
            raise _Panne("terminal MT5 ferme")
        raise KeyboardInterrupt

    monkeypatch.setattr("goldlab.live.run_iteration", iteration)
    monkeypatch.setattr("goldlab.live.reconnect", lambda config: None)

    config = _config(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run(config)

    journal = Path(config.journal_path)
    incidents = journal.with_suffix(".errors.jsonl")
    assert not journal.exists(), "aucun signal n'a ete produit, le journal doit rester vide"
    assert incidents.exists(), "l'incident n'a laisse aucune trace"
    rec = json.loads(incidents.read_text(encoding="utf-8").splitlines()[0])
    assert "terminal MT5 ferme" in rec["error"]
    assert rec["consecutive_failures"] == 1
    assert rec["timestamp"]


def test_le_compteur_de_pannes_repart_de_zero_apres_un_succes(tmp_path, monkeypatch):
    """Sinon le backoff continuerait de croitre apres le retour du terminal."""
    _neutralise_attente(monkeypatch)
    resultats = [_Panne("1"), None, _Panne("2"), KeyboardInterrupt()]
    appels = {"n": 0}

    def iteration(config, journal, state_path, seen, progress=None):
        issue = resultats[appels["n"]]
        appels["n"] += 1
        if issue is not None:
            raise issue
        return 0

    monkeypatch.setattr("goldlab.live.run_iteration", iteration)
    monkeypatch.setattr("goldlab.live.reconnect", lambda config: None)

    config = _config(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run(config)

    incidents = Path(config.journal_path).with_suffix(".errors.jsonl")
    compteurs = [json.loads(l)["consecutive_failures"]
                 for l in incidents.read_text(encoding="utf-8").splitlines()]
    assert compteurs == [1, 1], f"compteur non reinitialise : {compteurs}"


def test_une_reconnexion_ratee_ne_tue_pas_la_boucle(tmp_path, monkeypatch):
    """Le terminal peut mettre plusieurs minutes a revenir ; on continue d'essayer."""
    _neutralise_attente(monkeypatch)
    appels = {"n": 0}

    def iteration(config, journal, state_path, seen, progress=None):
        appels["n"] += 1
        if appels["n"] >= 3:
            raise KeyboardInterrupt
        raise _Panne("pas de connexion")

    def reconnexion_ratee(config):
        raise RuntimeError("mt5.initialize a echoue : (-10005, 'IPC timeout')")

    monkeypatch.setattr("goldlab.live.run_iteration", iteration)
    monkeypatch.setattr("goldlab.live.reconnect", reconnexion_ratee)

    with pytest.raises(KeyboardInterrupt):
        run(_config(tmp_path))
    assert appels["n"] == 3


def test_le_garde_fou_compte_demo_arrete_bien_le_bot(tmp_path, monkeypatch):
    """La seule erreur de reconnexion qui doit tuer la boucle.

    Se reconnecter a un compte REEL et continuer a envoyer des ordres serait
    exactement ce que le garde-fou existe pour empecher.
    """
    _neutralise_attente(monkeypatch)

    def iteration(config, journal, state_path, seen, progress=None):
        raise _Panne("session perdue")

    def reconnexion_sur_compte_reel(config):
        raise RuntimeError("Compte 123 n'est pas un compte demo (trade_mode=0) — arret.")

    monkeypatch.setattr("goldlab.live.run_iteration", iteration)
    monkeypatch.setattr("goldlab.live.reconnect", reconnexion_sur_compte_reel)

    with pytest.raises(RuntimeError, match="demo"):
        run(_config(tmp_path))
