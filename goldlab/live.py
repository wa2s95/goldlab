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
  - risque fixe (% du solde) par trade, lot normalise sur volume_step et
    borne par volume_min/volume_max ;
  - arret des entrees si le R cumule du jour tombe a --daily-loss-limit ou
    en-dessous ;
  - SL/TP verifies contre SYMBOL_TRADE_STOPS_LEVEL : distance trop faible ->
    trade refuse et journalise comme tel, jamais envoye au broker.
"""
from __future__ import annotations

import argparse
import json
import sys
import time as time_module
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:                                   # pragma: no cover
    mt5 = None

from .strategy import generate_signals

BAR_SECONDS = 15 * 60


@dataclass
class LiveConfig:
    symbol: str = "XAUUSD"
    n_bars: int = 5000                    # historique recharge a chaque iteration
    journal_path: str = "live_signals.jsonl"
    close_margin_s: float = 3.0           # marge apres la cloture avant de lire MT5
    strategy_kwargs: dict = field(default_factory=dict)

    live_orders: bool = False             # sans ce flag : paper-trading, aucun ordre envoye
    magic: int = 20260724
    risk_pct: float = 0.005
    daily_loss_limit_R: float = -2.0
    max_positions: int = 1
    slippage_points: int = 20             # deviation max toleree par order_send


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

    closed = df.index + pd.Timedelta(seconds=BAR_SECONDS) <= server_now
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


def normalize_volume(step: float, vol_min: float, vol_max: float, raw_volume: float) -> float:
    """Arrondit au pas de volume du symbole et borne par volume_min/volume_max."""
    if raw_volume <= 0 or step <= 0:
        return 0.0
    vol = round(raw_volume / step) * step
    vol = max(vol_min, min(vol_max, vol))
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


def place_order(config: LiveConfig, side: int, sl: float, tp: float) -> dict:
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
    if not validate_stops(info, price, sl, tp):
        return {"status": "rejected", "reason": "distance SL/TP < SYMBOL_TRADE_STOPS_LEVEL"}

    volume = compute_lot_size(info, account.balance, config.risk_pct, abs(price - sl))
    if volume <= 0:
        return {"status": "rejected", "reason": "volume calcule nul (SL trop proche ou solde insuffisant)"}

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
        return {"status": "rejected", "reason": f"retcode={result.retcode} ({result.comment})"}
    return {"status": "filled", "ticket": result.order, "volume": volume, "price": result.price}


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
    opening = next((o for o in orders if o.type in (mt5.ORDER_TYPE_BUY, mt5.ORDER_TYPE_SELL)), None)
    if opening is None or opening.sl == 0:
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
    deals = mt5.history_deals_get(day_start.to_pydatetime(), server_now.to_pydatetime())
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


def _guard_reason(config: LiveConfig, state: dict, n_open_positions: int) -> str | None:
    if n_open_positions >= config.max_positions:
        return f"{n_open_positions} position(s) deja ouverte(s) (max={config.max_positions})"
    if state["cum_R"] <= config.daily_loss_limit_R:
        return f"limite de perte journaliere atteinte (cum_R={state['cum_R']:.2f} R)"
    return None


def _next_bar_close(now: datetime) -> datetime:
    epoch = now.timestamp()
    next_boundary = (int(epoch) // BAR_SECONDS + 1) * BAR_SECONDS
    return datetime.fromtimestamp(next_boundary, tz=timezone.utc)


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
        "order": order_result,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run(config: LiveConfig) -> None:
    """Boucle infinie : attend chaque cloture de bougie M15, journalise chaque
    signal, et — si config.live_orders — tente reellement l'ordre derriere.
    """
    journal = Path(config.journal_path)
    seen = _load_seen_timestamps(journal)
    print(f"{len(seen)} signaux deja journalises dans {journal}")

    state_path = journal.with_suffix(".state.json")
    if config.live_orders:
        enforce_demo_account()
        existing = magic_positions(config.symbol, config.magic)
        print(f"Ordres reels ACTIFS (magic={config.magic}). "
              f"{len(existing)} position(s) existante(s) relue(s) au demarrage.")

    while True:
        target = _next_bar_close(datetime.now(timezone.utc)) + timedelta(seconds=config.close_margin_s)
        _sleep_until(target)

        server_now = current_server_time(config.symbol)
        df = fetch_history(config.symbol, config.n_bars, server_now)
        if df.empty:
            continue

        ev = generate_signals(df, **config.strategy_kwargs)
        if ev.empty:
            continue

        # generate_signals() est rejoue sur toute la fenetre n_bars a chaque
        # iteration (comme le backtest) : sans ce filtre sur df.index[-1], un
        # journal vide ou absent au demarrage ferait passer TOUT l'historique
        # de la fenetre pour "nouveau" et enverrait un ordre reel pour chaque
        # signal passe en une seule rafale. Seule la bougie qui vient de se
        # clore peut produire un signal reellement nouveau ; `seen` ne sert
        # plus qu'a eviter un doublon si une meme cloture est retraitee.
        last_closed = df.index[-1]
        new = ev[(ev.index == last_closed) & (~ev.index.isin(seen))]
        for t, row in new.iterrows():
            order_result = {"status": "paper"}
            if config.live_orders:
                state = reconcile_daily_R(state_path, config.symbol, config.magic, server_now)
                n_open = len(magic_positions(config.symbol, config.magic))
                reason = _guard_reason(config, state, n_open)
                order_result = (
                    {"status": "skipped", "reason": reason} if reason
                    else place_order(config, int(row["side"]), float(row["sl"]), float(row["tp"]))
                )

            log_signal(journal, t, row, order_result)
            seen.add(t)
            print(f"[{t}] {'long' if row['side'] == 1 else 'short'} "
                  f"entry={row['entry']:.2f} sl={row['sl']:.2f} tp={row['tp']:.2f} "
                  f"-> {order_result['status']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="XAUUSD")
    ap.add_argument("--n-bars", type=int, default=5000)
    ap.add_argument("--journal", default="live_signals.jsonl")
    ap.add_argument("--login", type=int, default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--server", default=None)
    ap.add_argument("--mt5-path", default=None)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--fib-hi", type=float, default=0.618)
    ap.add_argument("--live-orders", action="store_true",
                    help="passe reellement les ordres sur MT5 (defaut : paper-trading, "
                         "aucun ordre envoye)")
    ap.add_argument("--magic", type=int, default=20260724, help="magic number dedie a ce bot")
    ap.add_argument("--risk-pct", type=float, default=0.005, help="risque par trade, en %% du solde")
    ap.add_argument("--daily-loss-limit", type=float, default=-2.0,
                    help="arret des entrees si le R cumule du jour descend a ce niveau ou en-dessous")
    ap.add_argument("--deviation", type=int, default=20, help="slippage max tolere, en points")
    args = ap.parse_args()

    connect(login=args.login, password=args.password, server=args.server, path=args.mt5_path)
    config = LiveConfig(
        symbol=args.symbol, n_bars=args.n_bars, journal_path=args.journal,
        strategy_kwargs={"k": args.k, "rr": args.rr, "fib_hi": args.fib_hi},
        live_orders=args.live_orders, magic=args.magic, risk_pct=args.risk_pct,
        daily_loss_limit_R=args.daily_loss_limit, slippage_points=args.deviation,
    )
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
