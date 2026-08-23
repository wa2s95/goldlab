#!/usr/bin/env python3
"""Tableau de bord LOCAL du bot : toutes les donnees traitees, tous les feux.

Pourquoi local et pas publie : MetaTrader 5 est un processus Windows qu'on
atteint par IPC via la bibliotheque Python. Aucune page hebergee ailleurs n'a
de chemin vers lui. Ce serveur tourne donc sur la meme machine que le terminal
et que le bot, et sert une page qui l'interroge toutes les 5 secondes.

    python dashboard_live.py          # http://127.0.0.1:8765

CE MODULE NE DECIDE RIEN. Il ne passe aucun ordre, n'ecrit dans aucun journal,
ne touche a aucune position. Il lit, il affiche. Le setup surveille est calcule
en appelant `strategy.zigzag_pivots` — la MEME fonction que le bot — plutot
qu'en reimplementant la geometrie : une seconde implementation divergerait tot
ou tard et le tableau de bord mentirait precisement quand il compterait.

CE QUE SIGNIFIE UN FEU VERT
---------------------------
« Les conditions que CE bot exige sont reunies », et rien d'autre. Pas « ce
trade sera gagnant », pas « le marche est favorable ». Chaque feu est adosse a
un critere chiffre et a sa source : un garde-fou du code, ou une mesure de
SCALPING.md / RESULTATS_STRATEGIES.md / MACRO.md / ENTREE_ZONE.md.

Un feu reste ROUGE en permanence, et c'est deliberé — celui du fond. La
strategie n'a pas d'avantage demontrable : Deflated Sharpe cumule 0,041 sur le
TEST, il en faudrait 0,95. Sans lui, une page pleine de feux verts se lirait
comme une invitation a trader ce systeme en reel. Elle n'en est pas une.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))

import MetaTrader5 as mt5                                    # noqa: E402

from goldlab.features import adx, atr, macd, rsi             # noqa: E402
from goldlab.live import (M15_SECONDS, _epoch_seconds, _next_bar_close,   # noqa: E402
                          current_server_time, fetch_history,
                          server_offset_seconds)
from goldlab.macro import BROKER_TZ, is_blocked              # noqa: E402
from goldlab.strategy import zigzag_pivots                   # noqa: E402

# Doivent refleter run_bot_scalping.ps1 — sinon la page decrit un autre bot.
SYMBOLE, MAGIC = "XAUUSD", 20260724
K, FIB_LO, FIB_HI, FIB_STOP, RR = 3.0, 0.50, 0.786, 0.786, 3.0
MIN_LEG_ATR, MAX_WAIT, SL_CAP_ATR, ATR_N = 3.0, 96, 3.0, 14
MIN_RISK_ATR = 0.2
MAX_HOLD_BARS, MAX_SPREAD_RATIO, DAILY_LIMIT_R = 32, 0.08, -2.0
MAX_POSITIONS, MAX_ENTRY_DRIFT, MAX_BAR_LAG = 1, 0.25, 1.0
N_BARS, PORT = 1500, 8765

TICK_PERIME_S = 120          # au-dela : marche ferme (pause quotidienne, week-end)

# Sensibilite au spread, MESUREE sur le segment TEST (2024-11 -> 2026-07) avec la
# configuration de production. Sert a situer le spread COURANT sur une courbe
# reelle plutot que sur une intuition.
SPREAD_ESPERANCE = [(6, 0.0868), (8, 0.0843), (12, 0.0793), (14, 0.0768),
                    (20, 0.0694), (26, 0.0621), (36, 0.0502)]
SPREAD_VERT, SPREAD_ORANGE = 12.0, 20.0        # au-dela de 20 pts : -20 % d'esperance

# Resultats de recherche, figes. Chacun porte sa source : une page qui affiche un
# chiffre sans dire d'ou il vient finit par le laisser vieillir en silence.
ANALYSES = [
    {"question": "Y a-t-il du repaint ou du lookahead ?",
     "reponse": "Non — 37 signaux sur 37 identiques au backtest",
     "detail": "1 500 réveils rejoués barre par barre, fenêtre glissante de 5 000 barres. "
               "Écart max sur side / entry / sl / tp / risk : 0,00e+00.",
     "etat": "vert", "source": "audit 2026-08-22"},
    {"question": "L'espérance est-elle positive hors échantillon ?",
     "reponse": "+0,087 R sur le TEST, négative sur les deux autres régimes",
     "detail": "train +0,052 (n=1392) · TEST +0,087 (n=987) · 2013-2020 −0,139 (n=5205) · "
               "2021 −0,139 (n=824). L'avantage ne survit pas au changement de régime.",
     "etat": "orange", "source": "SCALPING.md §5"},
    {"question": "L'avantage résiste-t-il à la correction du data-snooping ?",
     "reponse": "Non — Deflated Sharpe cumulé 0,041, il en faut 0,95",
     "detail": "2 661 configurations essayées sur 13,6 ans. Même la configuration de "
               "référence échoue : 0,949 en lecture locale, 0,041 en lecture cumulée.",
     "etat": "rouge", "source": "ENTREE_ZONE.md §7"},
    {"question": "Entrer strictement dans la zone Fibonacci aide-t-il ?",
     "reponse": "Non — dégrade l'espérance sur les quatre segments",
     "detail": "Le coût est fixe en dollars : entrer plus profond réduit le risque et "
               "AUGMENTE le coût/risque (0,027 → 0,035). Les 58 % d'entrées hors zone "
               "rapportent autant que les autres (+0,064 contre +0,068 R, p = 0,94).",
     "etat": "rouge", "source": "ENTREE_ZONE.md"},
    {"question": "La confirmation RSI / MACD aide-t-elle ?",
     "reponse": "Non — gagne sur le train, perd sur le TEST",
     "detail": "+0,068 contre +0,052 sur le train (t = 1,14, du bruit), puis +0,062 contre "
               "+0,087 sur le TEST. Divise le nombre de trades par 2,5. DSR 0,41.",
     "etat": "rouge", "source": "MACRO.md §2"},
    {"question": "Le filtre calendrier macro change-t-il l'espérance ?",
     "reponse": "Non — 36 entrées concernées en 13,6 ans, p = 0,59",
     "detail": "La question est close par le dénombrement, pas par le résultat. Le filtre "
               "reste actif comme règle d'EXÉCUTION : la bougie d'annonce fait 5 × "
               "l'amplitude médiane et le slippage y dépasse les 8 points facturés.",
     "etat": "orange", "source": "MACRO.md §3"},
    {"question": "Le méta-labeling apporte-t-il quelque chose ?",
     "reponse": "Non — ne bat pas un tirage aléatoire",
     "detail": "+0,150 R en walk-forward contre +0,123 sans filtre, mais un tirage ALÉATOIRE "
               "du même nombre de trades fait aussi bien ou mieux 31,7 % du temps.",
     "etat": "rouge", "source": "RESULTATS.md"},
    {"question": "Peut-on prédire la direction du prix ?",
     "reponse": "Non — Brier Skill Score négatif sur les trois régimes",
     "detail": "Le modèle ne bat pas le taux de base. C'est ce résultat qui a fait abandonner "
               "l'étude d'ablation : ablater les entrées d'un modèle sans compétence ne peut "
               "produire qu'un classement de bruit.",
     "etat": "rouge", "source": "predict_direction.py"},
    {"question": "Une autre famille d'entrée marche-t-elle mieux ?",
     "reponse": "Non — les quatre familles échouent hors régime",
     "detail": "342 configurations, 4 familles (fib, donchian, meanrev, ma_pullback). En H4 "
               "donchian devient la seule positive, mais 3 années négatives consécutives "
               "dans le TEST et un DSR de 0,000.",
     "etat": "rouge", "source": "RESULTATS_STRATEGIES.md"},
    {"question": "Le spread réel du broker est-il tenable ?",
     "reponse": "Oui pour l'instant — 8 pts médian contre 6 en backtest",
     "detail": "L'espérance TEST passe de +0,087 à +0,084 (8 pts) ou +0,077 (14 pts). "
               "Le seuil de rentabilité est vers 35-40 points de spread.",
     "etat": "vert", "source": "audit 2026-08-22"},
]

# Date de gel des ANALYSES et du feu de fond ci-dessous : la derniere fois que
# ces chiffres ont ete calcules. Contrairement au reste de la page (marche,
# setup, positions), rien ici ne se recalcule a chaque requete — relancer une
# etude qui change un de ces resultats ne se reflete PAS tant que cette
# constante et la liste ANALYSES ne sont pas mises a jour a la main.
ANALYSES_FIGEES_LE = "2026-08-22"

CACHE_TTL_S = 3.0
_cache: dict = {"t": 0.0, "d": None}
_verrou = threading.Lock()
_connecte = False


def _mt5_deja_lance() -> bool:
    """Le terminal MT5 tourne-t-il deja, independamment de ce module ?

    `mt5.initialize()` LANCE le terminal automatiquement s'il n'est pas deja
    ouvert — comportement documente de la bibliotheque, mais dangereux ici :
    ce tableau de bord interroge /api toutes les 5 s des qu'un onglet est
    ouvert. Sans ce garde-fou, un onglet epingle ou restaure par Chrome au
    demarrage suffisait a demarrer MT5 tout seul, sans la moindre action de
    l'utilisateur — exactement le symptome « j'ouvre Chrome, MT5 s'ouvre ».
    `tasklist` evite d'ajouter une dependance (psutil) pour une simple
    detection de processus.
    """
    try:
        sortie = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq terminal64.exe", "/NH"],
            capture_output=True, text=True, timeout=5,
        )
        return "terminal64.exe" in sortie.stdout
    except Exception:
        return False          # prudence : si on ne peut pas verifier, on ne lance rien


def _assurer_connexion() -> bool:
    """Ouvre la session MT5 une seule fois, la rouvre si elle est tombee.

    Reinitialiser a chaque requete marchait, mais faisait battre l'IPC du
    terminal toutes les 5 secondes alors que le bot s'en sert au meme moment.

    NE JAMAIS lancer le terminal soi-meme (voir `_mt5_deja_lance`) : ce module
    lit, il ne demarre rien.
    """
    global _connecte
    if _connecte and mt5.terminal_info() is not None:
        return True
    if not _mt5_deja_lance():
        _connecte = False
        return False
    _connecte = bool(mt5.initialize())
    return _connecte


def _f(x) -> float | None:
    """Un NaN n'est pas serialisable en JSON et ne doit pas devenir 0.0."""
    try:
        v = float(x)
        return None if v != v else round(v, 5)
    except (TypeError, ValueError):
        return None


def feu(cle, libelle, etat, valeur, critere, source, bloquant=False) -> dict:
    """Un feu = un critere CHIFFRE, sa valeur courante, et d'ou vient le seuil."""
    return {"cle": cle, "libelle": libelle, "etat": etat, "valeur": valeur,
            "critere": critere, "source": source, "bloquant": bloquant}


def esperance_au_spread(pts: float | None) -> float | None:
    """Interpole l'esperance TEST mesuree pour un spread donne."""
    if pts is None:
        return None
    xs = [p for p, _ in SPREAD_ESPERANCE]
    ys = [e for _, e in SPREAD_ESPERANCE]
    return round(float(np.interp(pts, xs, ys)), 4)


# --------------------------------------------------------------------------
# Lecture des donnees
# --------------------------------------------------------------------------

def journal_courant() -> Path | None:
    fichiers = sorted(RACINE.glob("live_signals*.jsonl"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    return fichiers[0] if fichiers else None


def lire_journal(p: Path | None) -> dict:
    if p is None or not p.exists():
        return {"fichier": None, "n": 0, "statuts": {}, "dernier": None}
    lignes = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    statuts: dict[str, int] = {}
    for r in lignes:
        s = (r.get("order") or {}).get("status", "?")
        statuts[s] = statuts.get(s, 0) + 1
    import datetime as _dt
    modifie = _dt.datetime.fromtimestamp(p.stat().st_mtime)
    return {"fichier": p.name, "n": len(lignes), "statuts": statuts,
            "modifie": modifie.isoformat(timespec="minutes"),
            "age_jours": round((_dt.datetime.now() - modifie).total_seconds() / 86400, 1),
            "dernier": lignes[-1] if lignes else None}


def champs_bruts(df: pd.DataFrame) -> dict:
    """Tout ce que MT5 donne sur la derniere barre close, utilise ou non."""
    d = df.iloc[-1]
    a = atr(df, ATR_N)
    return {
        "t": str(df.index[-1]),
        "open": _f(d["open"]), "high": _f(d["high"]),
        "low": _f(d["low"]), "close": _f(d["close"]),
        "amplitude": _f(d["high"] - d["low"]),
        "corps": _f(abs(d["close"] - d["open"])),
        "sens": "haussière" if d["close"] > d["open"] else
                ("baissière" if d["close"] < d["open"] else "plate"),
        "volume": _f(d.get("volume")),
        "spread_barre": _f(d.get("spread")),
        "atr14": _f(a.iloc[-1]),
        "atr_median_fenetre": _f(a.median()),
        "amplitude_mediane": _f((df["high"] - df["low"]).median()),
        "spread_median_fenetre": _f(df["spread"].median()) if "spread" in df else None,
    }


def indicateurs_non_utilises(df: pd.DataFrame) -> list[dict]:
    """Indicateurs CALCULABLES que la strategie de production n'appelle jamais.

    Les montrer evite de croire qu'ils entrent dans la decision ; les cacher
    ferait croire qu'ils n'existent pas.
    """
    c = df["close"]
    m = macd(c)
    return [
        {"nom": "RSI(14)", "valeur": _f(rsi(c, 14).iloc[-1]),
         "usage": "option --confirm, désactivée (mesurée non rentable)"},
        {"nom": "MACD histogramme", "valeur": _f(m["hist"].iloc[-1]),
         "usage": "option --confirm, désactivée (mesurée non rentable)"},
        {"nom": "ADX(14)", "valeur": _f(adx(df, 14).iloc[-1]),
         "usage": "stratégies donchian / meanrev uniquement, jamais fib"},
        {"nom": "Volume (tick)", "valeur": _f(df["volume"].iloc[-1]) if "volume" in df else None,
         "usage": "chargé depuis MT5, jamais lu par la décision"},
        {"nom": "Spread de barre", "valeur": _f(df["spread"].iloc[-1]) if "spread" in df else None,
         "usage": "coût du BACKTEST ; le live utilise le spread du tick"},
    ]


def setup_surveille(df: pd.DataFrame) -> dict:
    """Ce que le bot regarde en ce moment : le dernier setup encore vivant.

    Reproduit la LECTURE de generate_signals, pas sa decision : on s'arrete a
    « la zone est-elle touchee, le setup est-il encore dans sa fenetre » et on
    ne conclut jamais a une entree. L'entree reste l'affaire du bot.
    """
    a = atr(df, ATR_N).to_numpy()
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    pivots = zigzag_pivots(df, k=K, atr_n=ATR_N)
    if len(pivots) < 2:
        return {"arme": False, "motif": "moins de deux pivots dans la fenêtre",
                "n_pivots": len(pivots)}

    p0, p1 = pivots[-2], pivots[-1]
    jambe = abs(p1["price"] - p0["price"])
    seuil = MIN_LEG_ATR * a[p1["i_confirm"]]
    dernier = len(df) - 1
    ecoulees = dernier - p1["i_confirm"]
    restantes = MAX_WAIT - ecoulees

    long = p1["kind"] == "H"
    if long:
        z_hi, z_lo = p1["price"] - FIB_LO * jambe, p1["price"] - FIB_HI * jambe
    else:
        z_lo, z_hi = p1["price"] + FIB_LO * jambe, p1["price"] + FIB_HI * jambe
    stop = p1["price"] - FIB_STOP * jambe if long else p1["price"] + FIB_STOP * jambe

    base = {
        "sens": "achat" if long else "vente",
        # Nommes explicitement plutot que deduits d'un min/max cote page : sur une
        # VENTE le niveau le plus HAUT est le 78,6 %, sur un ACHAT c'est le 50 %.
        "niveau_50": _f(z_hi if long else z_lo),
        "niveau_786": _f(z_lo if long else z_hi),
        "pivot_depart": _f(p0["price"]), "pivot_impulsion": _f(p1["price"]),
        "t_impulsion": str(df.index[p1["i"]]), "t_confirme": str(df.index[p1["i_confirm"]]),
        "jambe": _f(jambe),
        "jambe_atr": _f(jambe / a[p1["i_confirm"]]) if a[p1["i_confirm"]] else None,
        "seuil_jambe": _f(seuil), "n_pivots": len(pivots),
        "zone_haut": _f(z_hi), "zone_bas": _f(z_lo), "stop": _f(stop),
        "atr": _f(a[dernier]), "prix": _f(c[dernier]),
        "barres_ecoulees": int(ecoulees), "barres_restantes": int(restantes),
    }

    if not (jambe >= seuil):
        return {**base, "arme": False, "motif": "jambe trop courte (moins de 3 × ATR)"}
    if restantes <= 0:
        return {**base, "arme": False, "motif": f"fenêtre expirée ({MAX_WAIT} barres)"}

    debut = p1["i_confirm"] + 1
    touchee, invalide, i_touche = False, False, None
    for i in range(debut, len(df)):
        if l[i] <= z_hi and h[i] >= z_lo:
            if not touchee:
                touchee, i_touche = True, i
        if touchee and ((long and l[i] < stop) or (not long and h[i] > stop)):
            invalide = True
            break

    dans_zone = z_lo <= c[dernier] <= z_hi
    bougie_ok = (c[dernier] > o[dernier]) if long else (c[dernier] < o[dernier])
    fib_risque = abs(c[dernier] - stop)
    risque = min(fib_risque, SL_CAP_ATR * a[dernier]) if a[dernier] == a[dernier] else None

    if invalide:
        motif = "invalidé : le 78,6 % a été cassé pendant l'attente"
    elif not touchee:
        motif = "en attente : le prix n'a pas encore atteint la zone"
    else:
        motif = "zone touchée : le bot attend une bougie de confirmation"

    return {**base, "arme": not invalide, "motif": motif,
            "zone_touchee": touchee,
            "t_touche": str(df.index[i_touche]) if i_touche is not None else None,
            "invalide": invalide, "prix_dans_zone": bool(dans_zone),
            "bougie_dans_le_sens": bool(bougie_ok),
            "risque_projete": _f(risque), "fib_risque": _f(fib_risque),
            "risque_atr": _f(risque / a[dernier]) if risque and a[dernier] else None,
            "degenere": bool(risque is not None and risque < MIN_RISK_ATR * a[dernier]),
            "tp_projete": _f(c[dernier] + (1 if long else -1) * RR * risque) if risque else None}


# --------------------------------------------------------------------------
# Les feux
# --------------------------------------------------------------------------

def calculer_feux(d: dict) -> list[dict]:
    """Un feu par condition que le bot exige, avec son seuil et sa source.

    `bloquant=True` : tant qu'il est rouge, aucun ordre ne peut partir. Les
    autres sont informatifs — ils degradent la qualite du contexte sans
    l'interdire.
    """
    F: list[dict] = []
    m, c, b, s = d.get("marche"), d.get("compte"), d.get("barres"), d.get("setup") or {}

    if c:
        F.append(feu("demo", "Compte démo", "vert" if c["demo"] else "rouge",
                     "démo" if c["demo"] else "RÉEL",
                     "le bot refuse de démarrer sur un compte réel",
                     "live.enforce_demo_account", bloquant=True))
    if m:
        F.append(feu("marche", "Marché ouvert", "vert" if m["ouvert"] else "rouge",
                     f"dernier tick il y a {m['age_tick_s']} s",
                     f"tick de moins de {TICK_PERIME_S} s — sans tick frais, "
                     "aucune barre ne peut être confirmée",
                     "live.fetch_history", bloquant=True))
        pts = m.get("spread_pts")
        if pts is not None:
            etat = "vert" if pts <= SPREAD_VERT else ("orange" if pts <= SPREAD_ORANGE else "rouge")
            esp = esperance_au_spread(pts)
            F.append(feu("spread_abs", "Spread absolu", etat, f"{pts:.0f} pts",
                         f"vert ≤ {SPREAD_VERT:.0f} pts, rouge > {SPREAD_ORANGE:.0f} pts · "
                         f"espérance TEST interpolée à ce spread : {esp:+.4f} R",
                         "table de sensibilité mesurée, audit 2026-08-22"))
    if b:
        retard = b["retard_s"]
        # Marche ferme : `retard` est calcule contre une horloge serveur GELEE au
        # dernier tick. Il vaudrait 899 s un dimanche comme un mardi, et afficher
        # vert sur une barre vieille de 22 h serait exactement le faux signal que
        # ces feux existent pour eviter. On le declare non mesurable.
        if m and not m["ouvert"]:
            F.append(feu("fraicheur", "Fraîcheur de la barre", "gris",
                         "non mesurable — marché fermé",
                         "le retard se calcule contre l'heure du dernier tick, "
                         "figée depuis la clôture",
                         "garde-fou B2, live._guard_reason"))
        else:
            F.append(feu("fraicheur", "Fraîcheur de la barre",
                         "vert" if retard <= M15_SECONDS else "rouge",
                         f"{retard} s après clôture",
                         f"ordre refusé au-delà de {MAX_BAR_LAG:g} barre ({M15_SECONDS} s)",
                         "garde-fou B2, live._guard_reason", bloquant=True))
    ma = d.get("macro")
    if ma is not None:
        F.append(feu("macro", "Fenêtre macro", "rouge" if ma["bloque"] else "vert",
                     ma["annonce"] or "hors fenêtre",
                     "aucune entrée dans les ±30 min d'un NFP / FOMC",
                     "règle d'exécution, MACRO.md §3", bloquant=True))

    pos = d.get("positions") or []
    F.append(feu("positions", "Place disponible",
                 "vert" if len(pos) < MAX_POSITIONS else "rouge",
                 f"{len(pos)} / {MAX_POSITIONS} ouverte(s)",
                 f"maximum {MAX_POSITIONS} position simultanée",
                 "live.LiveConfig.max_positions", bloquant=True))

    j = d.get("jour")
    if j and j.get("cum_R") is not None:
        F.append(feu("perte_jour", "Limite de perte du jour",
                     "vert" if j["cum_R"] > DAILY_LIMIT_R else "rouge",
                     f"{j['cum_R']:+.2f} R",
                     f"arrêt des entrées à {DAILY_LIMIT_R:g} R",
                     "live._guard_reason", bloquant=True))

    if not s.get("sens"):
        F.append(feu("setup", "Setup détecté", "rouge", s.get("motif", "aucun"),
                     "il faut deux pivots ZigZag confirmés",
                     "strategy.zigzag_pivots", bloquant=True))
        return F

    F.append(feu("setup", "Setup vivant", "vert" if s.get("arme") else "rouge",
                 f"{s['sens']} — {s['motif']}",
                 "un setup non invalidé par la cassure du 78,6 %",
                 "strategy.generate_signals", bloquant=True))

    ja = s.get("jambe_atr")
    if ja is not None:
        F.append(feu("jambe", "Jambe d'impulsion",
                     "vert" if ja >= MIN_LEG_ATR else "rouge", f"{ja:.2f} × ATR",
                     f"minimum {MIN_LEG_ATR:g} × ATR, sinon le setup est ignoré",
                     "min_leg_atr, strategy.generate_signals", bloquant=True))

    rest = s.get("barres_restantes")
    if rest is not None:
        etat = "rouge" if rest <= 0 else ("orange" if rest <= 8 else "vert")
        F.append(feu("fenetre", "Fenêtre d'attente", etat,
                     f"{rest} barres ({rest * 15 / 60:.1f} h)",
                     f"le setup expire après {MAX_WAIT} barres",
                     "max_wait, strategy.generate_signals"))

    F.append(feu("zone", "Prix dans la zone",
                 "vert" if s.get("prix_dans_zone") else
                 ("orange" if s.get("zone_touchee") else "rouge"),
                 "dans la zone" if s.get("prix_dans_zone") else
                 ("zone déjà touchée" if s.get("zone_touchee") else "pas encore atteinte"),
                 "la mèche doit toucher [50 % ; 78,6 %] du retracement",
                 "strategy.generate_signals"))

    F.append(feu("bougie", "Bougie dans le sens",
                 "vert" if s.get("bougie_dans_le_sens") else "orange",
                 "oui" if s.get("bougie_dans_le_sens") else "non",
                 "la bougie de confirmation doit clôturer dans le sens de l'impulsion",
                 "strategy.generate_signals"))

    ra = s.get("risque_atr")
    if ra is not None:
        F.append(feu("risque", "Risque non dégénéré",
                     "rouge" if s.get("degenere") else "vert", f"{ra:.2f} × ATR",
                     f"minimum {MIN_RISK_ATR:g} × ATR — une entrée collée à son stop est rejetée",
                     "garde-fou de qualité du signal", bloquant=True))

    if m and s.get("risque_projete"):
        ratio = (m["ask"] - m["bid"]) / s["risque_projete"]
        F.append(feu("spread_risque", "Spread / risque",
                     "vert" if ratio <= MAX_SPREAD_RATIO else "rouge", f"{ratio:.1%} de R",
                     f"entrée refusée au-delà de {MAX_SPREAD_RATIO:.0%} du risque",
                     "live.place_order", bloquant=True))
    return F


def verdict(feux: list[dict], setup: dict) -> dict:
    """Vert seulement si RIEN ne bloque un ordre en ce moment.

    Ne dit jamais qu'un trade serait gagnant : c'est une lecture de conditions
    d'EXECUTION, a lire avec le feu de fond qui, lui, reste rouge.
    """
    bloquants = [f for f in feux if f["bloquant"]]
    rouges = [f["libelle"] for f in bloquants if f["etat"] == "rouge"]
    oranges = [f["libelle"] for f in feux if f["etat"] == "orange"]
    if rouges:
        return {"etat": "rouge", "bloquants": rouges, "attention": oranges,
                "motif": f"{len(rouges)} condition(s) bloquante(s) non remplie(s)"}
    pret = bool(setup.get("prix_dans_zone") and setup.get("bougie_dans_le_sens"))
    return {"etat": "vert" if pret else "orange", "bloquants": [], "attention": oranges,
            "motif": "toutes les conditions d'exécution sont réunies" if pret else
                     "rien ne bloque, mais le prix n'est pas dans la zone "
                     "avec une bougie de confirmation"}


# --------------------------------------------------------------------------
# Instantane
# --------------------------------------------------------------------------

def instantane() -> dict:
    """Un cliche complet. Toute panne est renvoyee, jamais levee."""
    maintenant = datetime.now(timezone.utc)
    age_analyses = (maintenant.date() - datetime.fromisoformat(ANALYSES_FIGEES_LE).date()).days
    out: dict = {"ts_utc": maintenant.isoformat(timespec="seconds"),
                 "erreurs": [], "analyses": ANALYSES,
                 "analyses_figees_le": ANALYSES_FIGEES_LE,
                 "analyses_age_jours": age_analyses,
                 "config": {"symbole": SYMBOLE, "magic": MAGIC, "k": K, "rr": RR,
                            "fib_hi": FIB_HI, "sl_cap_atr": SL_CAP_ATR,
                            "time_stop": MAX_HOLD_BARS, "risque_pct": 0.5,
                            "max_spread_ratio": MAX_SPREAD_RATIO,
                            "max_entry_drift": MAX_ENTRY_DRIFT}}
    try:
        if not _mt5_deja_lance():
            out["mt5_non_lance"] = True
            return out
        if not _assurer_connexion():
            out["erreurs"].append(f"mt5.initialize : {mt5.last_error()}")
            return out

        ti, ai = mt5.terminal_info(), mt5.account_info()
        out["mt5"] = {"terminal": ti.name, "build": ti.build,
                      "connecte": bool(ti.connected)} if ti else None
        if ai:
            out["compte"] = {"login": ai.login, "serveur": ai.server,
                             "demo": ai.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
                             "solde": _f(ai.balance), "equity": _f(ai.equity),
                             "devise": ai.currency}

        srv = current_server_time(SYMBOLE)
        tick = mt5.symbol_info_tick(SYMBOLE)
        info = mt5.symbol_info(SYMBOLE)
        age_tick = time.time() - (_epoch_seconds(srv) - server_offset_seconds(
            datetime.now(timezone.utc), BROKER_TZ))
        out["marche"] = {
            "heure_serveur": str(srv), "fuseau": BROKER_TZ,
            "bid": _f(tick.bid), "ask": _f(tick.ask),
            "spread_pts": _f((tick.ask - tick.bid) / info.point) if info else None,
            "age_tick_s": int(max(age_tick, 0)), "ouvert": age_tick < TICK_PERIME_S,
        }
        if info:
            out["symbole"] = {"digits": info.digits, "point": _f(info.point),
                              "tick_size": _f(info.trade_tick_size),
                              "tick_value": _f(info.trade_tick_value),
                              "volume_step": _f(info.volume_step),
                              "volume_min": _f(info.volume_min),
                              "volume_max": _f(info.volume_max),
                              "stops_level": info.trade_stops_level}

        df = fetch_history(SYMBOLE, N_BARS, srv)
        derniere = df.index[-1]
        out["barres"] = {"n": len(df), "derniere_close": str(derniere),
                         "fermee_a": str(derniere + pd.Timedelta(seconds=M15_SECONDS)),
                         "retard_s": int(_epoch_seconds(srv)
                                         - (_epoch_seconds(derniere) + M15_SECONDS)),
                         "debut_fenetre": str(df.index[0])}
        out["champs"] = champs_bruts(df)
        out["non_utilises"] = indicateurs_non_utilises(df)

        maintenant = datetime.now(timezone.utc)
        out["prochain_reveil_utc"] = _next_bar_close(
            maintenant, M15_SECONDS,
            server_offset_seconds(maintenant, BROKER_TZ)).isoformat(timespec="seconds")

        out["setup"] = setup_surveille(df)
        quoi = is_blocked(srv, BROKER_TZ, 30, 30,
                          calendar_path=str(RACINE / "data/macro_events.csv"))
        out["macro"] = {"bloque": quoi is not None, "annonce": quoi}

        positions = [p for p in (mt5.positions_get(symbol=SYMBOLE) or []) if p.magic == MAGIC]
        out["positions"] = [{
            "ticket": p.ticket, "sens": "achat" if p.type == mt5.POSITION_TYPE_BUY else "vente",
            "volume": _f(p.volume), "ouverture": _f(p.price_open), "sl": _f(p.sl), "tp": _f(p.tp),
            "courant": _f(p.price_current), "profit": _f(p.profit),
            "age_h": _f((_epoch_seconds(srv) - p.time) / 3600),
            "age_barres": _f((_epoch_seconds(srv) - p.time) / M15_SECONDS),
            "time_stop_barres": MAX_HOLD_BARS,
            "R_latent": _f(p.profit / (abs(p.price_open - p.sl) / info.trade_tick_size
                                       * info.trade_tick_value * p.volume))
            if p.sl and info and info.trade_tick_size else None,
        } for p in positions]

        out["journal"] = lire_journal(journal_courant())
        etat = RACINE / "live_signals.state.json"
        if etat.exists():
            try:
                s = json.loads(etat.read_text(encoding="utf-8"))
                out["jour"] = {"date": s.get("day"), "cum_R": _f(s.get("cum_R")),
                               "limite_R": DAILY_LIMIT_R}
            except json.JSONDecodeError:
                pass

        out["feux"] = calculer_feux(out)
        out["verdict"] = verdict(out["feux"], out["setup"])
    except Exception as exc:                      # le tableau de bord ne meurt jamais
        global _connecte
        _connecte = False                         # la prochaine requete reconnectera
        out["erreurs"].append(f"{type(exc).__name__}: {exc}")
    return out


def instantane_cache() -> dict:
    with _verrou:
        if _cache["d"] is not None and time.time() - _cache["t"] < CACHE_TTL_S:
            return _cache["d"]
        _cache["d"], _cache["t"] = instantane(), time.time()
        return _cache["d"]


PAGE = (RACINE / "dashboard_live.html").read_text(encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api"):
            corps = json.dumps(instantane_cache(), ensure_ascii=False).encode("utf-8")
            ctype = "application/json; charset=utf-8"
        else:
            corps = PAGE.encode("utf-8")
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def log_message(self, *a):
        pass


def main() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Tableau de bord : http://127.0.0.1:{PORT}")
    print("Lecture seule — aucun ordre, aucune ecriture. Ctrl+C pour arreter.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nArret.")
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
