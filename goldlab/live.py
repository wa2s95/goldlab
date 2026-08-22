"""Paper-trading (et, avec --live-orders, execution reelle) MT5.

A chaque cloture de bougie, on recharge l'historique recent et on appelle
generate_signals() — exactement la meme fonction que le backtest, aucune
reimplementation — puis on journalise en JSON chaque signal (timestamp,
side, entry, sl, tp), qu'il donne lieu a un ordre ou non.
compare_live_backtest.py sert a prouver que ce journal est identique a ce
que produirait le backtest sur la meme periode.

Par defaut aucun ordre n'est envoye (paper-trading). Le flag --live-orders
active l'execution reelle sur MT5, avec les garde-fous suivants, verifies au
demarrage ou a chaque tentative d'entree :

  - compte DEMO obligatoire (mt5.ACCOUNT_TRADE_MODE_DEMO), sinon on refuse
    de demarrer ;
  - magic number dedie sur tous les ordres, jamais touche a une position
    ouverte a la main ;
  - au demarrage, relecture des positions existantes portant ce magic avant
    toute nouvelle entree (pas de doublon apres un redemarrage) ;
  - maximum 1 position ouverte simultanement ;
  - risque fixe (% du solde) par trade, lot arrondi VERS LE BAS sur
    volume_step et plafonne a volume_max ; sous volume_min le trade est
    refuse plutot que remonte au lot minimal — remonter reviendrait a risquer
    plus que --risk-pct sans que rien ne l'indique ;
  - arret des entrees si le R cumule du jour tombe a --daily-loss-limit ou
    en-dessous ;
  - SL/TP normalises au pas de cotation du symbole puis verifies contre
    SYMBOL_TRADE_STOPS_LEVEL : distance trop faible -> trade refuse et
    journalise comme tel, jamais envoye au broker ;
  - filtre de spread : entree refusee si le spread courant depasse
    --max-spread-ratio du risque du trade ;
  - derive d'execution : entree refusee si le prix disponible s'ecarte de plus
    de --max-entry-drift du risque par rapport au prix de SIGNAL. Sans lui, la
    seule borne etait « le prix est encore entre SL et TP », soit 1 R de
    tolerance de chaque cote ;
  - barre rattrapee : si la barre de decision a plus de --max-bar-lag barres
    au moment de l'ordre, le signal est journalise mais l'ordre n'est pas
    envoye. Une barre rattrapee vient d'un tick en retard, pas d'une decision
    fraiche ;
  - filtre calendrier macro : entree refusee dans la fenetre d'une annonce
    (NFP, FOMC — voir MACRO.md et data/macro_events.csv). Le signal reste
    journalise, seul l'ordre est refuse, avec le nom de l'annonce ;
  - TIME-STOP : toute position du magic ouverte depuis plus de
    --max-hold-bars barres est fermee au marche.

La boucle ne s'arrete pas sur une erreur d'iteration : une session MT5 perdue
est journalisee dans `<journal>.errors.jsonl`, la connexion est rouverte, et
la boucle reprend. Seuls Ctrl+C et le garde-fou "compte non demo" l'arretent.
Chaque barre sans signal imprime un battement de coeur — a ~1 trade par
semaine, un bot mort et un marche calme se ressemblent trop pour etre
distingues autrement.

Le time-stop n'est pas une option de confort : le backtest resout chaque
trade avec une barriere temporelle (max_bars dans labeling.apply_triple_barrier).
Sans equivalent ici, le live et le backtest ne decrivent pas la meme
strategie — une position peut rester ouverte indefiniment alors que le
backtest l'aurait soldee, et, avec max_positions=1, bloquer toutes les
entrees suivantes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time as time_module
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:                                   # pragma: no cover
    mt5 = None

from .data import TIMEFRAMES, resample_ohlc
from .macro import BROKER_TZ, is_blocked
from .strategies import REGISTRY, get_strategy
from .strategy import generate_signals

M15_SECONDS = 15 * 60
BAR_SECONDS = M15_SECONDS      # conserve pour compatibilite ; voir LiveConfig.bar_seconds


@dataclass
class LiveConfig:
    symbol: str = "XAUUSD"
    n_bars: int = 5000                    # historique recharge a chaque iteration
    journal_path: str = "live_signals.jsonl"
    close_margin_s: float = 3.0           # marge apres la cloture avant de lire MT5
    strategy_kwargs: dict = field(default_factory=dict)

    # Nom dans le registre de `strategies.py`. "fib" reproduit exactement le
    # comportement historique en passant par strategy.generate_signals.
    strategy: str = "fib"

    # Echelle de temps de DECISION. Les bougies sont toujours demandees en M15
    # a MT5 puis reagregees par `data.resample_ohlc` — la MEME fonction que le
    # backtest. Demander directement du H4 au broker serait plus simple mais
    # ses bornes de bougies dependent de son fuseau serveur : elles ne
    # coincideraient pas forcement avec celles du backtest, et live et backtest
    # ne mesureraient plus la meme strategie. C'est exactement le type d'ecart
    # que compare_live_backtest.py sert a detecter.
    timeframe: str = "M15"

    # Parametres de connexion, conserves pour pouvoir REOUVRIR la session apres
    # une coupure sans intervention humaine (voir reconnect / run).
    login: int | None = None
    password: str | None = None
    server: str | None = None
    mt5_path: str | None = None

    live_orders: bool = False             # sans ce flag : paper-trading, aucun ordre envoye
    magic: int = 20260724
    risk_pct: float = 0.005
    daily_loss_limit_R: float = -2.0
    max_positions: int = 1
    slippage_points: int = 20             # deviation max toleree par order_send

    # duree maximale de detention, en barres de DECISION (voir bar_seconds), pas
    # en barres M15. Doit valoir le meme nombre que le max_bars passe a
    # apply_triple_barrier dans le backtest, sinon live et backtest ne mesurent
    # pas la meme strategie. 32 barres M15 = 8 h ; 6 barres H4 = 24 h.
    max_hold_bars: int = 32
    # spread maximal tolere a l'entree, en fraction du risque du trade. Au-dela
    # de ~0.10 l'esperance mesuree en backtest s'effondre (voir SCALPING.md).
    max_spread_ratio: float = 0.08

    # retard maximal tolere entre la CLOTURE de la barre de decision et l'envoi
    # de l'ordre, en barres de decision. En marche normale ce retard vaut
    # close_margin_s (3 s) ; il ne devient grand que sur une barre RATTRAPEE
    # (voir run_iteration). Une barre rattrapee doit rester journalisee — sinon
    # le journal ne decrit plus la meme strategie que le backtest — mais son
    # ordre n'a plus de sens : le prix a eu une barre entiere pour partir.
    max_bar_lag_bars: float = 1.0

    # ecart maximal tolere entre le prix du SIGNAL (cloture de la barre de
    # decision) et le prix reellement disponible au moment de l'ordre, exprime
    # en fraction du risque du trade. 0 desactive le controle.
    #
    # Rien ne le bornait jusqu'ici : place_order verifiait seulement que le prix
    # vivait encore entre SL et TP, c'est-a-dire une tolerance de 1 R vers le
    # haut et de 1 R vers le bas. Un remplissage a 0,8 R du signal etait donc
    # accepte, avec un lot recalcule — mais le trade execute n'a plus grand
    # rapport avec celui que le backtest a mesure, qui entre a la cloture plus
    # 8 points de slippage (soit ~1,4 % de R au risque median de 5,85 $).
    # 0.25 est un choix de prudence, pas une mesure : au-dela d'un quart de R,
    # un TP a 3 R devient un TP a 2,75 ou 3,25 R et le taux de reussite du
    # backtest ne decrit plus ce trade.
    max_entry_drift: float = 0.25

    # --- filtre calendrier macro (voir MACRO.md). Actif par defaut, mais pas
    # pour une raison d'esperance : elle est mesuree NULLE (49 trades en
    # 13,6 ans tombent dans une fenetre, p = 0,93). C'est une regle
    # d'EXECUTION — la bougie d'annonce fait 5 x l'amplitude mediane, le
    # slippage reel y depasse largement les 8 points que le backtest facture,
    # et le risque du trade n'y veut plus rien dire.
    macro_filter: bool = True
    macro_before_min: int = 30
    macro_after_min: int = 30
    macro_calendar: str = "data/macro_events.csv"
    # Fuseau du serveur du broker. Verifiable par
    # `python -m goldlab.macro --verify` : la bougie d'annonce doit y faire
    # plusieurs fois l'amplitude mediane.
    data_tz: str = BROKER_TZ

    @property
    def bar_seconds(self) -> int:
        """Duree d'une barre de DECISION, en secondes."""
        return TIMEFRAMES[self.timeframe] * 60


def connect(login: int | None = None, password: str | None = None,
           server: str | None = None, path: str | None = None) -> None:
    """Ouvre la connexion au terminal MT5 local."""
    if mt5 is None:
        raise RuntimeError("Le package MetaTrader5 n'est pas installe.")
    ok = mt5.initialize(path=path) if path else mt5.initialize()
    if not ok:
        raise RuntimeError(f"mt5.initialize a echoue : {mt5.last_error()}")
    if login is not None:
        if not mt5.login(login, password=password, server=server):
            raise RuntimeError(f"mt5.login a echoue : {mt5.last_error()}")


def aggregate_closed(df15: pd.DataFrame, timeframe: str,
                     server_now: pd.Timestamp) -> pd.DataFrame:
    """Reagrege des bougies M15 closes et ne garde que les barres TERMINEES.

    Le second point est le piege. Apres reagregation, la derniere bougie du
    resultat est presque toujours EN COURS : a 14h05, les M15 closes vont
    jusqu'a 14h00 et produisent une bougie H4 « 12h00 » qui ne contient que la
    moitie de sa periode. Decider dessus reviendrait a trader une bougie non
    cloturee — un signal qui n'existera peut-etre plus une fois la bougie
    finie, et qui ne correspond a rien dans le backtest.

    On applique donc le meme critere de cloture qu'en M15, mais a l'echelle
    cible : on ne garde `t` que si `t + duree_de_barre <= server_now`.
    """
    if timeframe == "M15":
        return df15
    out = resample_ohlc(df15, timeframe)
    duree = pd.Timedelta(minutes=TIMEFRAMES[timeframe])
    return out[out.index + duree <= server_now]


def fetch_history(symbol: str, n_bars: int, server_now: pd.Timestamp) -> pd.DataFrame:
    """Charge les dernieres bougies M15 CLOTUREES, index en heure serveur du broker.

    copy_rates_from_pos renvoie des timestamps dans le temps serveur du broker,
    jamais en UTC. On reste volontairement dans ce referentiel plutot que de le
    convertir : strategy.py ne depend d'aucune feature horaire absolue, et le
    CSV MT5 utilise par le backtest (goldlab/data.py::load_mt5_csv) est lui
    aussi en heure serveur, non converti. Le seul invariant a preserver est que
    live et backtest partagent le meme referentiel — une conversion UTC ici
    sans l'appliquer aussi au CSV a par le passe decale tous les signaux live
    de plusieurs heures par rapport au backtest (voir compare_live_backtest.py).

    On demande quelques barres de marge puis on rejette explicitement toute
    barre dont la cloture (time + 15 min) n'est pas strictement passee, en
    comparant a `server_now` (horodatage du dernier tick, donc lui aussi cote
    serveur) plutot qu'a l'horloge de la machine locale.
    """
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(f"Impossible de selectionner {symbol} dans le Market Watch")

    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, n_bars + 3)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"copy_rates_from_pos a echoue : {mt5.last_error()}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.rename(columns={"tick_volume": "volume"})
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    closed = df.index + pd.Timedelta(seconds=M15_SECONDS) <= server_now
    df = df[closed]

    cols = [c for c in ("open", "high", "low", "close", "volume", "spread") if c in df.columns]
    return df[cols].iloc[-n_bars:]


def current_server_time(symbol: str) -> pd.Timestamp:
    """Horodatage courant cote serveur broker, via le dernier tick.

    Sert de reference "maintenant" coherente avec les bougies de fetch_history
    (meme referentiel), sans jamais passer par une conversion UTC.
    """
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError(f"Impossible de lire le tick de {symbol} (symbole introuvable ?)")
    return pd.Timestamp(tick.time, unit="s")


def enforce_demo_account() -> None:
    """Refuse de continuer si le compte connecte n'est pas un compte demo.

    Garde-fou non contournable : des que --live-orders est actif, ce module
    envoie de vrais ordres marche. Jamais sur un compte reel.
    """
    info = mt5.account_info()
    if info is None:
        raise RuntimeError(f"account_info() indisponible : {mt5.last_error()}")
    if info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise RuntimeError(
            f"Compte {info.login} n'est pas un compte demo "
            f"(trade_mode={info.trade_mode}) — arret."
        )


def magic_positions(symbol: str, magic: int) -> list:
    """Positions ouvertes portant notre magic number, relues en direct depuis MT5

    (jamais depuis un etat local) pour ne jamais dupliquer une entree apres
    un redemarrage et pour appliquer la limite d'une position simultanee.
    """
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return []
    return [p for p in positions if p.magic == magic]


def _epoch_seconds(ts: pd.Timestamp) -> float:
    """Retour a l'epoch brut d'un Timestamp naive construit depuis MT5.

    fetch_history() et current_server_time() gardent volontairement le temps
    serveur du broker sans fuseau (voir data.py). `ts.value` est le nombre de
    nanosecondes depuis l'epoch sans aucune interpretation de fuseau : on
    retrouve donc exactement l'entier renvoye par MT5, c'est-a-dire la meme
    echelle que `position.time`. Passer par .timestamp() marcherait aussi mais
    supposerait implicitement que le naive est de l'UTC.
    """
    return ts.value / 1e9


def _to_mt5_utc(ts: pd.Timestamp) -> datetime:
    """Instant serveur naif -> datetime UTC tz-aware, pour les API MT5 datees.

    PIEGE MetaTrader5 : les fonctions qui prennent un intervalle
    (`history_deals_get`, `history_orders_get`, `copy_rates_range`) convertissent
    un `datetime` NAIF en appliquant le fuseau LOCAL de la machine — c'est la
    raison pour laquelle toute la documentation MetaQuotes construit ses dates
    avec `tzinfo=utc`. Or les instants de ce module (`current_server_time`,
    `position.time`, `deal.time`) sont des entiers epoch en heure SERVEUR : les
    passer naifs decalait la fenetre interrogee du decalage local (2 h a Paris
    l'ete), et les deals des 2 dernieres heures devenaient invisibles.

    On repasse donc par l'entier brut (`_epoch_seconds`) et on le represente en
    UTC explicite : MT5 le reprend alors tel quel, sans reinterpretation.
    """
    return datetime.fromtimestamp(_epoch_seconds(ts), tz=timezone.utc)


def normalize_price(symbol_info, price: float) -> float:
    """Aligne un prix sur le pas de cotation puis sur les digits du symbole.

    MT5 n'arrondit pas les SL/TP tout seul : un prix a 12 decimales issu d'un
    calcul flottant (0.786 * longueur de jambe, sl_cap_atr * ATR...) peut etre
    refuse par le broker en TRADE_RETCODE_INVALID_STOPS (10016). Le journal
    live en portait 85 sur 192 signaux.
    """
    step = symbol_info.trade_tick_size or symbol_info.point
    if step and step > 0:
        price = round(price / step) * step
    return round(price, symbol_info.digits)


def spread_ratio(tick, risk: float) -> float:
    """Spread courant rapporte au risque du trade (fraction de R)."""
    if risk <= 0:
        return float("inf")
    return (tick.ask - tick.bid) / risk


def normalize_volume(step: float, vol_min: float, vol_max: float, raw_volume: float) -> float:
    """Arrondit au pas de volume du symbole, SANS jamais depasser le risque vise.

    Deux choix ici, et tous les deux vont dans le sens prudent — parce que les
    deux autres sont silencieux :

    - **arrondi vers le BAS** et non au plus proche. `round()` pouvait monter
      d'un demi-pas : sur un lot calcule a 0,0151 il renvoyait 0,02, soit 32 %
      de risque en plus que le `--risk-pct` demande, sans rien dire.
    - **refus si le lot tombe sous `volume_min`**, au lieu de le remonter a
      `volume_min`. Remonter revient a trader une taille que personne n'a
      choisie : sur un petit solde, `--risk-pct 0.005` pouvait devenir 2 % ou
      5 % du compte. Mieux vaut un trade refuse et journalise qu'un trade
      surdimensionne et invisible.

    Le plafond `volume_max`, lui, est conserve : borner vers le bas ne peut
    jamais faire risquer plus que prevu.
    """
    if raw_volume <= 0 or step <= 0:
        return 0.0
    # +1e-9 : 0.03 / 0.01 vaut 2.9999999996 en flottant, et floor() rendrait 0.02.
    vol = math.floor(raw_volume / step + 1e-9) * step
    vol = min(vol, vol_max)
    if vol < vol_min - 1e-9:
        return 0.0
    decimals = len(str(step).split(".")[1].rstrip("0")) if "." in str(step) else 0
    return round(vol, decimals)


def compute_lot_size(symbol_info, balance: float, risk_pct: float, sl_distance: float) -> float:
    """Taille de lot pour risquer exactement `risk_pct` du solde sur `sl_distance`."""
    if sl_distance <= 0 or symbol_info.trade_tick_size <= 0:
        return 0.0
    risk_amount = balance * risk_pct
    loss_per_lot = sl_distance / symbol_info.trade_tick_size * symbol_info.trade_tick_value
    if loss_per_lot <= 0:
        return 0.0
    return normalize_volume(symbol_info.volume_step, symbol_info.volume_min,
                            symbol_info.volume_max, risk_amount / loss_per_lot)


def choose_filling_mode(symbol_info) -> int:
    """Lit les modes de remplissage supportes par le symbole (ENUM_SYMBOL_FILLING_MODE :
    bit 1 = FOK, bit 2 = IOC) plutot que d'en coder un en dur — chaque broker
    n'accepte pas les memes modes et order_send rejette sinon en INVALID_FILL.
    """
    mode = symbol_info.filling_mode
    if mode & 1:
        return mt5.ORDER_FILLING_FOK
    if mode & 2:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def validate_stops(symbol_info, entry_price: float, sl: float, tp: float) -> bool:
    """SL/TP doivent respecter SYMBOL_TRADE_STOPS_LEVEL (distance mini en points)."""
    min_dist = symbol_info.trade_stops_level * symbol_info.point
    if min_dist <= 0:
        return True
    return abs(entry_price - sl) >= min_dist and abs(entry_price - tp) >= min_dist


def place_order(config: LiveConfig, side: int, sl: float, tp: float,
                signal_entry: float | None = None) -> dict:
    """Envoie un ordre marche MT5 avec le magic number dedie.

    Ne leve jamais pour un simple refus : un rejet broker ou une distance de
    stops invalide sont des issues normales, journalisees comme telles.
    """
    info = mt5.symbol_info(config.symbol)
    tick = mt5.symbol_info_tick(config.symbol)
    account = mt5.account_info()
    if info is None or tick is None or account is None:
        return {"status": "error", "reason": f"donnees MT5 indisponibles : {mt5.last_error()}"}

    price = tick.ask if side == 1 else tick.bid
    sl, tp = normalize_price(info, sl), normalize_price(info, tp)

    # Le SL doit rester du bon cote du prix REEL d'execution, qui n'est plus
    # celui de la cloture de bougie ayant genere le signal.
    if (side == 1 and not (sl < price < tp)) or (side == -1 and not (tp < price < sl)):
        return {"status": "rejected",
                "reason": f"prix sorti de l'intervalle SL/TP depuis la cloture "
                          f"(price={price} sl={sl} tp={tp})"}

    risk = abs(price - sl)

    # Derive d'execution : le signal a ete calcule a la cloture de la barre, le
    # prix disponible ici est celui de MAINTENANT. Les deux se separent d'autant
    # plus que la barre est longue ou que l'ordre part en retard.
    if signal_entry is not None and config.max_entry_drift > 0 and risk > 0:
        derive = abs(price - signal_entry) / risk
        if derive > config.max_entry_drift:
            return {"status": "rejected",
                    "reason": f"prix d'execution {price} a {derive:.0%} du risque "
                              f"du prix de signal {signal_entry} "
                              f"(max {config.max_entry_drift:.0%})"}

    ratio = spread_ratio(tick, risk)
    if ratio > config.max_spread_ratio:
        return {"status": "rejected",
                "reason": f"spread {tick.ask - tick.bid:.2f} = {ratio:.1%} du risque "
                          f"(max {config.max_spread_ratio:.1%})"}

    if not validate_stops(info, price, sl, tp):
        return {"status": "rejected", "reason": "distance SL/TP < SYMBOL_TRADE_STOPS_LEVEL"}

    volume = compute_lot_size(info, account.balance, config.risk_pct, risk)
    if volume <= 0:
        return {"status": "rejected",
                "reason": f"volume calcule sous le minimum du symbole "
                          f"(risque {config.risk_pct:.2%} du solde sur une distance de "
                          f"{risk:.2f} — le lot minimal risquerait davantage)"}

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": config.symbol,
        "volume": volume,
        "type": mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": config.slippage_points,
        "magic": config.magic,
        "comment": "goldlab-fib",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": choose_filling_mode(info),
    }
    result = mt5.order_send(request)
    if result is None:
        return {"status": "error", "reason": f"order_send a renvoye None : {mt5.last_error()}"}
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"status": "rejected", "reason": f"retcode={result.retcode} ({result.comment})",
                "sent": {"price": price, "sl": sl, "tp": tp, "volume": volume}}
    return {"status": "filled", "ticket": result.order, "volume": volume,
            "price": result.price, "sl": sl, "tp": tp,
            "spread_ratio": round(ratio, 4)}


def close_position(config: LiveConfig, position, reason: str) -> dict:
    """Ferme une position au marche. Ne leve jamais : un refus est journalise."""
    info = mt5.symbol_info(position.symbol)
    tick = mt5.symbol_info_tick(position.symbol)
    if info is None or tick is None:
        return {"status": "error", "reason": f"donnees MT5 indisponibles : {mt5.last_error()}"}

    is_buy = position.type == mt5.POSITION_TYPE_BUY
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": position.symbol,
        "volume": position.volume,
        "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
        "position": position.ticket,
        "price": tick.bid if is_buy else tick.ask,
        "deviation": config.slippage_points,
        "magic": config.magic,
        "comment": f"goldlab-{reason}"[:31],      # MT5 tronque a 31 caracteres
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": choose_filling_mode(info),
    }
    result = mt5.order_send(request)
    if result is None:
        return {"status": "error", "reason": f"order_send a renvoye None : {mt5.last_error()}"}
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {"status": "rejected", "reason": f"retcode={result.retcode} ({result.comment})"}
    return {"status": "closed", "ticket": position.ticket, "price": result.price}


def enforce_time_stop(config: LiveConfig, server_now: pd.Timestamp) -> list[dict]:
    """Ferme les positions du magic detenues depuis plus de max_hold_bars barres.

    C'est l'equivalent live de la barriere temporelle du backtest
    (max_bars de labeling.apply_triple_barrier). Sans elle, un trade dont ni
    le SL ni le TP n'est atteint reste ouvert indefiniment : dans le journal
    de juillet 2026, le seul ordre reellement passe est reste ouvert 47 jours
    et a fait sauter les 106 signaux suivants via la limite max_positions=1.

    L'age est calcule en temps serveur broker des deux cotes (position.time et
    server_now viennent tous les deux de MT5), jamais depuis l'horloge locale.
    """
    if config.max_hold_bars <= 0:
        return []

    limit_s = config.max_hold_bars * config.bar_seconds
    now_s = _epoch_seconds(server_now)
    actions = []
    for p in magic_positions(config.symbol, config.magic):
        age_s = now_s - p.time
        if age_s < limit_s:
            continue
        res = close_position(config, p, "timestop")
        actions.append({"ticket": p.ticket,
                        "age_bars": round(age_s / config.bar_seconds, 1), **res})
        print(f"  time-stop : position {p.ticket} ouverte depuis "
              f"{age_s / 3600:.1f} h -> {res['status']}"
              + (f" ({res.get('reason', '')})" if res["status"] != "closed" else ""))
    return actions


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {"day": "", "cum_R": 0.0, "processed_deal_tickets": []}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state), encoding="utf-8")


def _deal_risk_amount(deal) -> float | None:
    """Reconstruit le risque (monnaie du compte) d'un trade cloture depuis
    l'ordre d'ouverture historique de MT5 — jamais depuis un etat local, pour
    rester correct meme apres un redemarrage du module.
    """
    orders = mt5.history_orders_get(position=deal.position_id)
    if not orders:
        return None
    # L'ordre de CLOTURE (SL/TP touche) porte le type OPPOSE — donc lui aussi
    # dans (BUY, SELL). Prendre "le premier du bon type" revenait a faire
    # confiance a l'ordre de la liste renvoyee par MT5, que rien ne documente.
    # S'il tombait sur la cloture, `sl == 0` renvoyait None : le deal etait
    # marque traite sans jamais incrementer cum_R, et la perte disparaissait du
    # garde-fou journalier — une defaillance dans le mauvais sens.
    # L'ouverture est celle qui a ete POSEE EN PREMIER : on trie explicitement.
    marche = [o for o in orders if o.type in (mt5.ORDER_TYPE_BUY, mt5.ORDER_TYPE_SELL)]
    if not marche:
        return None
    opening = min(marche, key=lambda o: (o.time_setup, o.ticket))
    if opening.sl == 0:
        return None
    info = mt5.symbol_info(deal.symbol)
    if info is None or info.trade_tick_size <= 0:
        return None
    risk_points = abs(opening.price_open - opening.sl)
    return risk_points / info.trade_tick_size * info.trade_tick_value * opening.volume_initial


def reconcile_daily_R(state_path: Path, symbol: str, magic: int,
                      server_now: pd.Timestamp) -> dict:
    """Met a jour le R cumule du jour (heure serveur du broker) a partir des
    deals MT5 fermes portant notre magic number, pour piloter la limite de
    perte journaliere.
    """
    state = _load_state(state_path)
    today = server_now.date().isoformat()
    if state.get("day") != today:
        state = {"day": today, "cum_R": 0.0, "processed_deal_tickets": []}

    day_start = server_now.normalize()
    deals = mt5.history_deals_get(_to_mt5_utc(day_start), _to_mt5_utc(server_now))
    for d in deals or []:
        deal_time = pd.Timestamp(d.time, unit="s")
        if (d.symbol != symbol or d.magic != magic or d.entry != mt5.DEAL_ENTRY_OUT
                or d.ticket in state["processed_deal_tickets"] or deal_time < day_start):
            continue
        risk = _deal_risk_amount(d)
        if risk:
            state["cum_R"] += d.profit / risk
        state["processed_deal_tickets"].append(d.ticket)

    _save_state(state_path, state)
    return state


def _guard_reason(config: LiveConfig, state: dict, n_open_positions: int,
                  server_now: pd.Timestamp | None = None,
                  bar_lag_s: float | None = None) -> str | None:
    if (bar_lag_s is not None and config.max_bar_lag_bars > 0
            and bar_lag_s > config.max_bar_lag_bars * config.bar_seconds):
        return (f"barre rattrapee : {bar_lag_s / 60:.0f} min apres sa cloture "
                f"(max {config.max_bar_lag_bars:g} barre) — signal journalise, "
                f"ordre non envoye")
    if n_open_positions >= config.max_positions:
        return f"{n_open_positions} position(s) deja ouverte(s) (max={config.max_positions})"
    if state["cum_R"] <= config.daily_loss_limit_R:
        return f"limite de perte journaliere atteinte (cum_R={state['cum_R']:.2f} R)"
    if config.macro_filter and server_now is not None:
        # Le signal reste JOURNALISE (compare_live_backtest.py doit continuer
        # de voir la meme liste de signaux que le backtest) ; seul l'ordre est
        # refuse, avec le nom de l'annonce en clair.
        quoi = is_blocked(server_now, config.data_tz, config.macro_before_min,
                          config.macro_after_min, calendar_path=config.macro_calendar)
        if quoi:
            return (f"fenetre macro {quoi} "
                    f"(-{config.macro_before_min}/+{config.macro_after_min} min)")
    return None


def server_offset_seconds(now_utc: datetime, data_tz: str) -> int:
    """Decalage heure serveur - UTC, a cet instant, d'apres le fuseau declare.

    Passe par `zoneinfo` et non par un ecart fixe : le broker suit le DST
    europeen (UTC+2 l'hiver, UTC+3 l'ete) et bascule un jour precis.
    """
    return int(now_utc.astimezone(ZoneInfo(data_tz)).utcoffset().total_seconds())


def _next_bar_close(now: datetime, bar_seconds: int = M15_SECONDS,
                    server_offset_s: int = 0) -> datetime:
    """Prochaine cloture de bougie de DECISION, dans le referentiel du BROKER.

    En H4 on ne se reveille que toutes les 4 h : se reveiller toutes les 15 min
    ferait relire l'historique 16 fois pour rien, et surtout ferait passer 15
    fois sur une bougie H4 encore en cours.

    `server_offset_s` est ce qui rend le calcul juste au-dela du M15. Les
    bougies sont horodatees en heure SERVEUR (voir fetch_history) et c'est donc
    la que tombent leurs frontieres. Or l'epoch UTC et l'epoch serveur different
    de 2 h ou 3 h : 7200 et 10800 sont divisibles par 900 et 3600 — donc M15 et
    H1 tombaient juste par accident — mais PAS par 14400. Resultat mesure en
    H4 : le bot se reveillait 2 h (hiver) a 3 h (ete) APRES la cloture de la
    bougie qu'il traitait. Aucune barre n'etait perdue ni doublee, l'ordre
    partait simplement avec 2 a 3 h de retard sur la decision — et le journal,
    lui, restait juste, ce qui rendait l'ecart invisible pour
    compare_live_backtest.py.

    Le defaut 0 conserve l'ancien comportement pour un appel sans decalage.
    """
    epoch_server = now.timestamp() + server_offset_s
    next_boundary = (int(epoch_server) // bar_seconds + 1) * bar_seconds
    return datetime.fromtimestamp(next_boundary - server_offset_s, tz=timezone.utc)


def _sleep_until(target: datetime) -> None:
    while True:
        remaining = (target - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            return
        time_module.sleep(min(remaining, 1.0))


def _load_seen_timestamps(path: Path) -> set[pd.Timestamp]:
    if not path.exists():
        return set()
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seen.add(pd.Timestamp(json.loads(line)["timestamp"]))
    return seen


def log_signal(path: Path, t: pd.Timestamp, row: pd.Series, order_result: dict) -> None:
    """Journalise le signal, qu'il ait donne lieu a un ordre ou non.

    Les champs timestamp/side/entry/sl/tp restent inchanges (compare_live_backtest.py
    n'utilise que ceux-la) ; `order` porte le resultat de la tentative d'execution.
    """
    rec = {
        "timestamp": t.isoformat(),
        "side": "long" if row["side"] == 1 else "short",
        "entry": float(row["entry"]),
        "sl": float(row["sl"]),
        "tp": float(row["tp"]),
        # champs de diagnostic : permettent de comparer a posteriori le
        # risque et la volatilite reellement rencontres en live a ceux du
        # backtest, sans rejouer la strategie.
        "risk": float(row["risk"]),
        "atr_entry": float(row["atr_entry"]),
        "risk_atr": float(row["risk"] / row["atr_entry"]) if row["atr_entry"] else None,
        "order": order_result,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def reconnect(config: LiveConfig) -> None:
    """Ferme puis rouvre la session MT5 a partir des parametres de `config`.

    Une session MT5 peut mourir sans que le processus python s'en rende compte
    autrement que par un appel qui echoue : terminal redemarre, mise a jour du
    broker, machine en veille, perte de reseau. Rouvrir coute une seconde ;
    ne pas le faire coutait la totalite du paper-trading restant.
    """
    try:
        mt5.shutdown()
    except Exception:                                # pragma: no cover - defensif
        pass
    connect(login=config.login, password=config.password,
            server=config.server, path=config.mt5_path)
    if config.live_orders:
        # Le garde-fou demo n'est pas negociable : apres une reconnexion, rien
        # ne garantit que le terminal pointe encore sur le meme compte.
        enforce_demo_account()


def log_incident(path: Path, when: datetime, exc: BaseException,
                 consecutifs: int) -> None:
    """Trace une iteration ratee dans un fichier separe du journal de signaux.

    Separe, et pas dans le journal : `_load_seen_timestamps` et
    `compare_live_backtest.py` lisent chaque ligne du journal comme un signal.
    Un incident n'en est pas un, il n'a pas a polluer la comparaison
    live/backtest — mais il doit laisser une trace, sinon un bot mort et un
    marche sans signal se ressemblent exactement.
    """
    rec = {"timestamp": when.isoformat(), "error": f"{type(exc).__name__}: {exc}",
           "consecutive_failures": consecutifs}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _retry_delay(consecutifs: int, bar_seconds: int) -> float:
    """Attente avant nouvelle tentative : 5 s, 10 s, 20 s... plafonnee a une barre.

    Inutile de marteler un terminal eteint, inutile aussi d'attendre plus
    longtemps qu'une barre : au-dela, la boucle normale reprend la main d'
    elle-meme a la prochaine cloture.
    """
    return min(5.0 * 2 ** min(consecutifs - 1, 30), float(bar_seconds))


def run_iteration(config: LiveConfig, journal: Path, state_path: Path,
                  seen: set, progress: dict | None = None) -> int:
    """Une passe complete : time-stop, rechargement, strategie, journalisation.

    Retourne le nombre de signaux nouveaux journalises. Toute erreur remonte a
    l'appelant, qui decide de reconnecter — cette fonction ne rattrape rien
    elle-meme pour ne jamais masquer une panne en la transformant en silence.
    """
    server_now = current_server_time(config.symbol)

    # Le time-stop s'applique AVANT d'envisager une entree : une position
    # arrivee a echeance doit liberer la place pour le signal de la barre
    # courante, sinon la limite max_positions la ferait sauter.
    if config.live_orders:
        enforce_time_stop(config, server_now)

    # On demande assez de M15 pour reconstituer n_bars barres de decision.
    ratio = config.bar_seconds // M15_SECONDS
    df15 = fetch_history(config.symbol, config.n_bars * ratio + 4 * ratio, server_now)
    df = aggregate_closed(df15, config.timeframe, server_now)
    if df.empty:
        return 0

    last_closed = df.index[-1]
    ev = get_strategy(config.strategy)(df, **config.strategy_kwargs)

    # generate_signals() est rejoue sur toute la fenetre n_bars a chaque
    # iteration (comme le backtest). Sans borne, un journal vide ou absent au
    # demarrage ferait passer TOUT l'historique de la fenetre pour "nouveau" et
    # enverrait un ordre reel pour chaque signal passe en une seule rafale.
    #
    # Borner a `df.index[-1]` reglait ce probleme mais en creait un autre, plus
    # discret : une barre non VUE etait une barre definitivement PERDUE.
    # fetch_history rejette la barre fraiche tant que `debut + duree <=
    # tick.time` est faux, et le tick peut avoir plusieurs secondes de retard
    # (session asiatique, coupure quotidienne 00h-01h serveur, jour ferie). Au
    # reveil suivant, `df.index[-1]` etait deja la barre d'apres : celle du
    # milieu n'etait jamais evaluee, et le battement de coeur affichait
    # sereinement « pas de signal ».
    #
    # On memorise donc la derniere barre TRAITEE et on rattrape tout ce qui
    # s'est clos depuis. `progress` absent (appel direct, tests) = ancien
    # comportement. Au demarrage `last_bar` vaut None : on ne prend que la
    # derniere barre, donc toujours pas de rafale historique.
    depuis = progress.get("last_bar") if progress is not None else None
    if progress is not None:
        progress["last_bar"] = last_closed

    if ev.empty:
        new = ev
    else:
        fenetre = ((ev.index == last_closed) if depuis is None
                   else ((ev.index > depuis) & (ev.index <= last_closed)))
        new = ev[fenetre & (~ev.index.isin(seen))]

    for t, row in new.iterrows():
        # Age de la DECISION : la barre `t` se decide a sa cloture, soit
        # t + une barre, pas a son ouverture.
        bar_lag_s = _epoch_seconds(server_now) - (_epoch_seconds(t) + config.bar_seconds)
        order_result = {"status": "paper"}
        if config.live_orders:
            state = reconcile_daily_R(state_path, config.symbol, config.magic, server_now)
            n_open = len(magic_positions(config.symbol, config.magic))
            reason = _guard_reason(config, state, n_open, server_now, bar_lag_s)
            order_result = (
                {"status": "skipped", "reason": reason} if reason
                else place_order(config, int(row["side"]), float(row["sl"]),
                                 float(row["tp"]), float(row["entry"]))
            )

        log_signal(journal, t, row, order_result)
        seen.add(t)
        retard = f" [rattrapee, {bar_lag_s / 60:.0f} min]" if bar_lag_s > config.bar_seconds else ""
        print(f"[{t}] {'long' if row['side'] == 1 else 'short'} "
              f"entry={row['entry']:.2f} sl={row['sl']:.2f} tp={row['tp']:.2f}"
              f"{retard} -> {order_result['status']}")

    if len(new) == 0:
        # Battement de coeur. Sans lui, « le bot n'a rien pris depuis 3 jours »
        # est indiscernable de « le bot est mort depuis 3 jours » — et cette
        # configuration ne prend qu'environ un trade par semaine.
        print(f"[{last_closed}] pas de signal "
              f"(barre {config.timeframe} close, "
              f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)")
    return len(new)


def run(config: LiveConfig) -> None:
    """Boucle infinie : attend chaque cloture de bougie, journalise chaque
    signal, et — si config.live_orders — tente reellement l'ordre derriere.

    La boucle ne meurt pas sur une erreur d'iteration. Une exception de
    `run_iteration` (tick illisible, copy_rates en echec, terminal ferme)
    signifie presque toujours une session MT5 perdue, pas une strategie
    invalide : on journalise l'incident, on reconnecte, on reprend. Seuls
    Ctrl+C et les garde-fous (compte non demo) arretent le bot.
    """
    journal = Path(config.journal_path)
    incidents = journal.with_suffix(".errors.jsonl")
    seen = _load_seen_timestamps(journal)
    print(f"{len(seen)} signaux deja journalises dans {journal}")

    state_path = journal.with_suffix(".state.json")
    if config.live_orders:
        enforce_demo_account()
        existing = magic_positions(config.symbol, config.magic)
        print(f"Ordres reels ACTIFS (magic={config.magic}). "
              f"{len(existing)} position(s) existante(s) relue(s) au demarrage.")

    # Derniere barre de decision effectivement traitee. Sert au rattrapage des
    # barres qu'un tick en retard aurait fait sauter (voir run_iteration).
    progress: dict = {"last_bar": None}

    consecutifs = 0
    while True:
        if consecutifs == 0:
            maintenant = datetime.now(timezone.utc)
            target = (_next_bar_close(maintenant, config.bar_seconds,
                                      server_offset_seconds(maintenant, config.data_tz))
                      + timedelta(seconds=config.close_margin_s))
        else:
            target = (datetime.now(timezone.utc)
                      + timedelta(seconds=_retry_delay(consecutifs, config.bar_seconds)))
        _sleep_until(target)

        try:
            run_iteration(config, journal, state_path, seen, progress)
            consecutifs = 0
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            consecutifs += 1
            log_incident(incidents, datetime.now(timezone.utc), exc, consecutifs)
            attente = _retry_delay(consecutifs, config.bar_seconds)
            print(f"  incident #{consecutifs} : {type(exc).__name__}: {exc} "
                  f"-> reconnexion dans {attente:.0f} s ({incidents})")
            try:
                reconnect(config)
            except RuntimeError as reco:
                # Un garde-fou (compte non demo) doit arreter le bot ; une
                # simple reconnexion ratee non — le terminal peut revenir.
                if "demo" in str(reco):
                    raise
                print(f"  reconnexion echouee : {reco}")


def build_strategy_kwargs(strategy: str, args) -> dict:
    """Assemble les arguments de la strategie et VALIDE les noms.

    La validation par signature n'est pas du zele. Un `--strat-param nn=48`
    mal orthographie serait sinon ignore en silence : le bot tournerait sur la
    valeur par defaut du canal en croyant appliquer 48, et le journal ne
    montrerait aucune anomalie. On refuse de demarrer plutot que de trader une
    configuration que personne n'a choisie.
    """
    import inspect

    kwargs = {"rr": args.rr, "exit_model": args.exit_model,
              "sl_atr": args.sl_atr, "sl_cap_atr": args.sl_cap_atr}
    if strategy == "fib":                      # parametres d'entree historiques
        kwargs.update(k=args.k, fib_hi=args.fib_hi,
                      entry_in_zone=args.entry_in_zone,
                      confirm=args.confirm, confirm_wait=not args.confirm_strict,
                      rsi_band=args.rsi_band, macd_mode=args.macd_mode)

    accepted = set(inspect.signature(get_strategy(strategy)).parameters)
    for item in args.strat_param:
        if "=" not in item:
            raise SystemExit(f"--strat-param attend NOM=VALEUR, recu : {item!r}")
        nom, _, brut = item.partition("=")
        nom = nom.strip()
        if nom not in accepted:
            raise SystemExit(
                f"--strat-param {nom!r} inconnu pour la strategie {strategy!r}. "
                f"Parametres acceptes : {sorted(accepted - {'df', 'kw'})}")
        try:
            val = float(brut)
        except ValueError:
            raise SystemExit(f"--strat-param {nom}={brut!r} n'est pas un nombre")
        kwargs[nom] = int(val) if val.is_integer() else val
    return kwargs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--n-bars", type=int, default=5000)
    ap.add_argument("--journal", default="live_signals.jsonl")
    ap.add_argument("--login", type=int, default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--server", default=None)
    ap.add_argument("--mt5-path", default=None)
    # --- strategie. Les defauts sont ceux retenus dans SCALPING.md, choisis
    # sur le segment train 2022-04 -> 2024-10 et mesures ailleurs. Ils ne sont
    # PAS les anciens defauts (k=2, rr=2, fib_hi=0.618), qui se sont reveles
    # la plus mauvaise configuration de toute la grille sur les 4 segments.
    ap.add_argument("--strategy", default="fib", choices=sorted(REGISTRY),
                    help="strategie d'entree, depuis le registre de strategies.py")
    ap.add_argument("--timeframe", default="M15", choices=sorted(TIMEFRAMES),
                    help="echelle de DECISION ; les bougies sont lues en M15 puis "
                         "reagregees par la meme fonction que le backtest")
    ap.add_argument("--strat-param", action="append", default=[], metavar="NOM=VALEUR",
                    help="parametre d'entree propre a la strategie, repetable "
                         "(ex : --strat-param n=48 --strat-param min_adx=0)")
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--rr", type=float, default=3.0)
    ap.add_argument("--fib-hi", type=float, default=0.786)
    ap.add_argument("--exit-model", default="fib_cap", choices=("fib", "atr", "fib_cap"),
                    help="placement des barrieres : 'fib' = 78.6%% de la jambe (historique), "
                         "'atr' = sl-atr x ATR, 'fib_cap' = fib plafonne a sl-cap-atr x ATR")
    ap.add_argument("--sl-atr", type=float, default=1.5,
                    help="multiplicateur ATR du stop, utilise si --exit-model atr")
    ap.add_argument("--sl-cap-atr", type=float, default=3.0,
                    help="plafond ATR du stop Fibonacci, utilise si --exit-model fib_cap")
    ap.add_argument("--max-hold-bars", type=int, default=32,
                    help="time-stop : fermeture au marche apres N barres de DECISION "
                         "(--timeframe), pas N barres M15 : 32 barres M15 = 8 h, mais "
                         "6 barres H4 = 24 h. Doit valoir le max_bars du backtest. "
                         "0 desactive.")
    ap.add_argument("--max-spread-ratio", type=float, default=0.08,
                    help="entree refusee si le spread depasse cette fraction du risque")
    ap.add_argument("--max-entry-drift", type=float, default=0.25,
                    help="entree refusee si le prix d'execution s'ecarte de plus de "
                         "cette fraction du risque du prix de signal. 0 desactive.")
    ap.add_argument("--max-bar-lag", type=float, default=1.0,
                    help="ordre refuse si la barre de decision a ete rattrapee plus "
                         "de N barres apres sa cloture (le signal reste journalise). "
                         "0 desactive.")
    ap.add_argument("--entry-in-zone", action="store_true",
                    help="exiger que le CLOSE de la bougie de confirmation soit lui aussi "
                         "dans la zone Fibonacci, pas seulement sa meche. Defaut : non "
                         "(comportement historique — 58 %% des entrees sont alors moins "
                         "profondes que 0.50). NON MESURE : voir strategy.generate_signals.")
    # --- confirmation d'elan. Defaut "none" : c'est le comportement mesure
    # dans SCALPING.md. MACRO.md montre qu'aucune variante ne bat la reference
    # hors echantillon — l'option existe, elle n'est pas recommandee.
    ap.add_argument("--confirm", default="none", choices=("none", "rsi", "macd", "both"),
                    help="second avis d'elan sur la bougie de confirmation (strategie fib)")
    ap.add_argument("--confirm-strict", action="store_true",
                    help="abandonner le setup si l'elan manque, au lieu d'attendre "
                         "une bougie ulterieure dans la zone")
    ap.add_argument("--rsi-band", type=float, default=55.0,
                    help="seuil RSI de la confirmation (long : RSI < seuil)")
    ap.add_argument("--macd-mode", default="slope", choices=("slope", "cross"),
                    help="'slope' = histogramme qui se redresse, 'cross' = en plus "
                         "la ligne MACD du bon cote de sa ligne de signal")
    # --- filtre calendrier macro
    ap.add_argument("--no-macro-filter", action="store_true",
                    help="ne pas refuser les entrees dans les fenetres d'annonce")
    ap.add_argument("--macro-before", type=int, default=30,
                    help="minutes bloquees AVANT une annonce")
    ap.add_argument("--macro-after", type=int, default=30,
                    help="minutes bloquees APRES une annonce")
    ap.add_argument("--macro-calendar", default="data/macro_events.csv",
                    help="dates FOMC/CPI ; le NFP est genere par regle")
    ap.add_argument("--data-tz", default=BROKER_TZ,
                    help="fuseau des horodatages du broker (verifiable par "
                         "python -m goldlab.macro --verify)")
    ap.add_argument("--live-orders", action="store_true",
                    help="passe reellement les ordres sur MT5 (defaut : paper-trading, "
                         "aucun ordre envoye)")
    ap.add_argument("--magic", type=int, default=20260724, help="magic number dedie a ce bot")
    ap.add_argument("--risk-pct", type=float, default=0.005, help="risque par trade, en %% du solde")
    ap.add_argument("--daily-loss-limit", type=float, default=-2.0,
                    help="arret des entrees si le R cumule du jour descend a ce niveau ou en-dessous")
    ap.add_argument("--deviation", type=int, default=20, help="slippage max tolere, en points")
    ap.add_argument("--max-positions", type=int, default=1,
                    help="positions simultanees portant le magic number")
    args = ap.parse_args()

    connect(login=args.login, password=args.password, server=args.server, path=args.mt5_path)
    config = LiveConfig(
        symbol=args.symbol, n_bars=args.n_bars, journal_path=args.journal,
        strategy=args.strategy, timeframe=args.timeframe,
        strategy_kwargs=build_strategy_kwargs(args.strategy, args),
        login=args.login, password=args.password, server=args.server,
        mt5_path=args.mt5_path,
        live_orders=args.live_orders, magic=args.magic, risk_pct=args.risk_pct,
        daily_loss_limit_R=args.daily_loss_limit, slippage_points=args.deviation,
        max_positions=args.max_positions, max_hold_bars=args.max_hold_bars,
        max_spread_ratio=args.max_spread_ratio,
        max_entry_drift=args.max_entry_drift, max_bar_lag_bars=args.max_bar_lag,
        macro_filter=not args.no_macro_filter,
        macro_before_min=args.macro_before, macro_after_min=args.macro_after,
        macro_calendar=args.macro_calendar, data_tz=args.data_tz,
    )
    print(f"Strategie : k={args.k} fib_hi={args.fib_hi} rr={args.rr} "
          f"exit={args.exit_model} "
          f"(sl_atr={args.sl_atr} sl_cap_atr={args.sl_cap_atr}) | "
          f"time-stop={args.max_hold_bars} barres {config.timeframe} "
          f"({args.max_hold_bars * config.bar_seconds / 3600:.1f} h) | "
          f"spread max={args.max_spread_ratio:.0%} du risque | "
          f"derive d'entree max={args.max_entry_drift:.0%} de R | "
          f"retard de barre max={args.max_bar_lag:g} barre")
    print(f"Confirmation : {args.confirm}"
          + (f" (RSI<{args.rsi_band:g}, MACD {args.macd_mode}, "
             f"{'setup abandonne' if args.confirm_strict else 'attente dans la zone'})"
             if args.confirm != "none" else "")
          + " | filtre macro : "
          + (f"-{args.macro_before}/+{args.macro_after} min autour de NFP/FOMC "
             f"({args.data_tz})" if not args.no_macro_filter else "desactive"))
    try:
        run(config)
    except KeyboardInterrupt:
        print("\nArret demande.")
    except RuntimeError as exc:
        print(f"Garde-fou : {exc}")
        return 1
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
