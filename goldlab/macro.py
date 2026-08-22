"""Calendrier macro : ne pas entrer dans la fenetre d'une annonce a fort impact.

Trois publications deplacent l'or plus que tout le reste : l'emploi americain
(NFP, premier vendredi du mois, 8h30 New York), l'inflation (CPI, 8h30 New
York) et les decisions du FOMC (14h00 New York). Dans les minutes qui
encadrent ces publications, le carnet se vide, le spread s'ecarte et la bougie
qui suit n'a plus de rapport avec la structure technique qui a produit le
signal : c'est le moment ou une entree de retracement a le moins de sens.

Ce module ne dit PAS que filtrer ces fenetres est rentable — c'est une
question de mesure, traitee dans `MACRO.md`. Il fournit le mecanisme, et
surtout il le fournit avec un referentiel horaire explicite.

REFERENTIEL HORAIRE — le seul piege serieux de ce fichier
---------------------------------------------------------
Les index de bougies de ce projet sont NAIFS et ne sont pas tous dans le meme
fuseau (voir `data.py` et `research.load_any`) :

  - export MT5 (2022-2026) et flux live : heure serveur du broker, en
    pratique EET/EEST — UTC+2 l'hiver, UTC+3 l'ete ;
  - export Dukascopy (2013-2021) : UTC.

Une annonce, elle, est calee sur l'heure de New York et suit le DST americain,
qui ne bascule pas les memes jours que l'europeen. Coder « NFP = 15h30 » en dur
serait donc faux plusieurs semaines par an, dans les deux jeux de donnees et
dans des sens differents. On passe donc systematiquement par des heures
localisees (`zoneinfo`), et l'appelant DECLARE le fuseau de ses donnees.

Le decalage suppose est verifiable sur les donnees elles-memes :
`python -m goldlab.macro --verify` mesure l'amplitude des bougies a l'heure
declaree de chaque annonce et la compare a une bougie ordinaire. Si le fuseau
etait faux, le pic ne tomberait pas sur la bonne barre.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")

# Fuseau du serveur du broker MT5. EET/EEST est la convention de la quasi
# totalite des brokers forex ; `--verify` permet de le confirmer sur les
# donnees plutot que de le croire.
BROKER_TZ = "Europe/Athens"
DUKASCOPY_TZ = "UTC"

# Heure de publication, en heure de New York.
HEURES_NY: dict[str, time] = {
    "nfp": time(8, 30),
    "cpi": time(8, 30),
    "fomc": time(14, 0),
}

CALENDAR_CSV = "data/macro_events.csv"


# --------------------------------------------------------------------------
# Dates des evenements
# --------------------------------------------------------------------------

def nfp_dates(debut: date, fin: date) -> list[date]:
    """Premiers vendredis de chaque mois entre `debut` et `fin` inclus.

    Le rapport sur l'emploi (Employment Situation) parait le premier vendredi
    du mois a 8h30 New York. La regle est celle du BLS et couvre la quasi
    totalite des cas ; les rares exceptions (report pour jour ferie, ou
    fermeture administrative comme en 2013 et 2018-2019) ne sont pas
    reconstituees ici. Une date manquante ne fait que laisser passer une
    fenetre, elle n'invente jamais d'evenement : c'est le sens d'erreur
    acceptable pour un filtre.
    """
    out = []
    y, m = debut.year, debut.month
    while (y, m) <= (fin.year, fin.month):
        d = date(y, m, 1)
        d += timedelta(days=(4 - d.weekday()) % 7)      # 4 = vendredi
        if debut <= d <= fin:
            out.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def load_calendar(path: str | Path = CALENDAR_CSV) -> pd.DataFrame:
    """Charge le calendrier CSV (colonnes : date, kind[, time_et]).

    Le fichier ne contient QUE ce qui ne se deduit pas d'une regle : dates du
    FOMC et publications du CPI. Le NFP, lui, est genere (voir `nfp_dates`).
    Un fichier absent n'est pas une erreur : le filtre se rabat alors sur le
    NFP seul, et le dit.
    """
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["date", "kind", "time_et"])
    cal = pd.read_csv(p, comment="#")
    cal["date"] = pd.to_datetime(cal["date"]).dt.date
    cal["kind"] = cal["kind"].str.strip().str.lower()
    if "time_et" not in cal.columns:
        cal["time_et"] = np.nan
    return cal.sort_values("date").reset_index(drop=True)


def event_times(debut: pd.Timestamp, fin: pd.Timestamp,
                kinds: tuple[str, ...] = ("nfp", "cpi", "fomc"),
                calendar_path: str | Path = CALENDAR_CSV) -> pd.DataFrame:
    """Instants des annonces sur [debut, fin], en UTC (tz-aware).

    Renvoie un DataFrame `kind`, `utc`. Les heures sont construites en heure de
    New York puis converties : le DST americain est donc gere par `zoneinfo`,
    jamais par un decalage fixe.
    """
    lignes: list[dict] = []

    if "nfp" in kinds:
        for d in nfp_dates(debut.date(), fin.date()):
            lignes.append({"kind": "nfp", "ny": datetime.combine(d, HEURES_NY["nfp"])})

    cal = load_calendar(calendar_path)
    for _, r in cal.iterrows():
        if r["kind"] not in kinds or r["kind"] == "nfp":
            continue
        if not (debut.date() <= r["date"] <= fin.date()):
            continue
        h = HEURES_NY.get(r["kind"], time(8, 30))
        if isinstance(r.get("time_et"), str) and r["time_et"].strip():
            hh, mm = r["time_et"].split(":")[:2]
            h = time(int(hh), int(mm))
        lignes.append({"kind": r["kind"], "ny": datetime.combine(r["date"], h)})

    if not lignes:
        return pd.DataFrame(columns=["kind", "utc"])

    ev = pd.DataFrame(lignes)
    ev["utc"] = [pd.Timestamp(d, tz=NY).tz_convert("UTC") for d in ev["ny"]]
    return ev[["kind", "utc"]].sort_values("utc").reset_index(drop=True)


def to_data_tz(utc: pd.Series | pd.DatetimeIndex, data_tz: str) -> pd.DatetimeIndex:
    """Convertit des instants UTC vers le referentiel NAIF des bougies.

    On retire volontairement le fuseau a la fin : les index de ce projet sont
    naifs, et comparer un Timestamp tz-aware a un index naif leve. Le fuseau
    n'est pas perdu pour autant, il est passe en argument — c'est ce qui rend
    l'hypothese visible dans les appels au lieu de la laisser implicite.
    """
    idx = pd.DatetimeIndex(pd.Series(utc).to_numpy(), tz="UTC")
    return idx.tz_convert(ZoneInfo(data_tz)).tz_localize(None)


# --------------------------------------------------------------------------
# Filtre
# --------------------------------------------------------------------------

def blocked_mask(index: pd.DatetimeIndex, data_tz: str,
                 before_min: int = 30, after_min: int = 30,
                 kinds: tuple[str, ...] = ("nfp", "cpi", "fomc"),
                 calendar_path: str | Path = CALENDAR_CSV) -> np.ndarray:
    """Masque booleen : la barre tombe-t-elle dans une fenetre d'annonce ?

    La fenetre est [annonce - before_min, annonce + after_min]. `before_min`
    n'est pas symetrique par accident : entrer 20 minutes AVANT une annonce est
    au moins aussi dangereux qu'entrer apres, puisque la position sera encore
    ouverte au moment du chiffre.
    """
    if len(index) == 0:
        return np.zeros(0, dtype=bool)

    ev = event_times(index[0] - pd.Timedelta(days=1),
                     index[-1] + pd.Timedelta(days=1), kinds, calendar_path)
    if ev.empty:
        return np.zeros(len(index), dtype=bool)

    quand = to_data_tz(ev["utc"], data_tz)
    debut = quand - pd.Timedelta(minutes=before_min)
    fin = quand + pd.Timedelta(minutes=after_min)

    # searchsorted plutot qu'une double boucle : ~500 evenements x 100 000
    # barres, c'est le seul endroit du module ou la vitesse compte.
    ordre = np.argsort(debut.to_numpy())
    d, f = debut.to_numpy()[ordre], fin.to_numpy()[ordre]
    f = np.maximum.accumulate(f)                 # fenetres fusionnees
    pos = np.searchsorted(d, index.to_numpy(), side="right") - 1
    ok = pos >= 0
    out = np.zeros(len(index), dtype=bool)
    out[ok] = index.to_numpy()[ok] <= f[pos[ok]]
    return out


def filter_events(ev: pd.DataFrame, index: pd.DatetimeIndex, data_tz: str,
                  bar: pd.Timedelta | None = None, **kw) -> pd.DataFrame:
    """Retire les entrees dont l'INSTANT DE DECISION tombe dans une fenetre.

    On filtre sur l'instant de decision et non sur la duree de detention :
    interdire aussi de TENIR une position pendant une annonce serait une autre
    regle (une sortie anticipee), qui se mesure separement et n'est pas
    melangee ici.

    L'instant de decision, c'est `t_entry + une barre`, pas `t_entry`. L'index
    d'une bougie est son OUVERTURE (label="left", voir data.resample_ohlc) ;
    la strategie, elle, decide et entre a sa CLOTURE. Filtrer sur `t_entry`
    testait donc une fenetre decalee d'une barre entiere par rapport a ce que
    le live teste (`live._guard_reason` interroge `is_blocked(server_now)`,
    c'est-a-dire l'instant reel de l'ordre). Mesure sur XAUUSD M15 2022-2026,
    config de production : 10 signaux sur 2 377 changeaient de camp — le
    backtest bloquait 19 entrees, le live en aurait bloque 13.

    `bar` est deduit de l'ecart median des barres si on ne le passe pas, ce qui
    marche aussi bien en M15 qu'en H4 et resiste aux trous du calendrier.
    """
    if ev.empty:
        return ev
    if bar is None:
        ecarts = pd.Series(pd.DatetimeIndex(index)).diff().median()
        bar = pd.Timedelta(0) if pd.isna(ecarts) else pd.Timedelta(ecarts)
    decision = pd.DatetimeIndex(ev.index) + bar
    return ev[~blocked_mask(decision, data_tz, **kw)]


def is_blocked(now: pd.Timestamp, data_tz: str, before_min: int = 30,
               after_min: int = 30, kinds: tuple[str, ...] = ("nfp", "cpi", "fomc"),
               calendar_path: str | Path = CALENDAR_CSV) -> str | None:
    """Version live : renvoie le nom de l'annonce qui bloque, ou None.

    Renvoyer le motif plutot qu'un booleen est deliberé : le journal doit
    pouvoir dire « refuse : fenetre fomc » et pas seulement « refuse ».
    """
    ev = event_times(now - pd.Timedelta(days=1), now + pd.Timedelta(days=1),
                     kinds, calendar_path)
    if ev.empty:
        return None
    quand = to_data_tz(ev["utc"], data_tz)
    for kind, t in zip(ev["kind"], quand):
        if t - pd.Timedelta(minutes=before_min) <= now <= t + pd.Timedelta(minutes=after_min):
            return kind
    return None


# --------------------------------------------------------------------------
# Verification du referentiel horaire, sur les donnees
# --------------------------------------------------------------------------

def verify(df: pd.DataFrame, data_tz: str,
           kinds: tuple[str, ...] = ("nfp", "cpi", "fomc"),
           calendar_path: str | Path = CALENDAR_CSV) -> pd.DataFrame:
    """Amplitude des bougies a l'heure declaree des annonces, vs bougie normale.

    C'est le test de realite du fuseau horaire : si la conversion est juste, la
    bougie qui contient l'annonce doit etre nettement plus large que la
    mediane. Un ratio proche de 1 signifie que le module regarde la mauvaise
    barre — et donc que le filtre bloquerait des bougies calmes en laissant
    passer l'annonce.
    """
    rng = (df["high"] - df["low"]).to_numpy()
    med = float(np.median(rng[rng > 0])) if (rng > 0).any() else np.nan
    ev = event_times(df.index[0], df.index[-1], kinds, calendar_path)
    if ev.empty:
        return pd.DataFrame(columns=["kind", "n", "ratio_median", "ratio_p90"])

    quand = to_data_tz(ev["utc"], data_tz)
    pos = df.index.searchsorted(quand, side="right") - 1     # barre contenant l'annonce
    lignes = []
    for kind in sorted(set(ev["kind"])):
        sel = (ev["kind"] == kind).to_numpy() & (pos >= 0)
        p = pos[sel]
        if len(p) == 0:
            continue
        r = rng[p]
        lignes.append({"kind": kind, "n": len(p),
                       "ratio_median": round(float(np.median(r) / med), 2),
                       "ratio_p90": round(float(np.quantile(r, 0.9) / med), 2)})
    return pd.DataFrame(lignes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true",
                    help="verifie le referentiel horaire sur les donnees")
    ap.add_argument("--csv", default="data/XAUUSD_M15_202204200100_202607240200.csv")
    ap.add_argument("--data-tz", default=BROKER_TZ)
    ap.add_argument("--calendar", default=CALENDAR_CSV)
    ap.add_argument("--before", type=int, default=30)
    ap.add_argument("--after", type=int, default=30)
    args = ap.parse_args()

    from .research import load_any

    df = load_any(args.csv)
    cal = load_calendar(args.calendar)
    print(f"{len(df):,} barres | {df.index[0]} -> {df.index[-1]} | fuseau declare : {args.data_tz}")
    print(f"calendrier : {len(cal)} evenements dans {args.calendar} "
          f"({', '.join(sorted(set(cal['kind']))) if len(cal) else 'vide'}) + NFP genere par regle\n")

    if args.verify:
        print("Amplitude de la bougie d'annonce / amplitude mediane :")
        print(verify(df, args.data_tz, calendar_path=args.calendar).to_string(index=False))
        print("\n(un ratio proche de 1 = mauvais fuseau ou mauvaises dates)")

    m = blocked_mask(df.index, args.data_tz, args.before, args.after,
                     calendar_path=args.calendar)
    print(f"\nfenetre +/-{args.before}/{args.after} min : {m.sum():,} barres bloquees "
          f"sur {len(m):,} ({100 * m.mean():.2f} %)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
