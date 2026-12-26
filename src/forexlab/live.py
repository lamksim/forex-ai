"""Demo forward-testing engine for MetaTrader 5 (Phase 4).

Runs one strategy on one pair, once per closed H1 bar:
    fetch closed bars -> strategy signal -> Risk Manager -> place/close orders -> log

Hard rules (constitution.md):
- Refuses to run on anything but a DEMO account.
- The Risk Manager sizes every order (0.25% risk) and halts on daily/weekly loss and
  max drawdown, using the account's real equity. Halt state survives restarts.
- Every order carries a server-side stop-loss, so a crash or sleep cannot leave an
  unprotected position.
- Only positions with this engine's magic number are ever touched.
- Creating a file named STOP (or STOP.txt) in the log folder flattens our positions and stops
  the engine. It is checked before anything else that could fail, and within seconds.
- When MT5's answer is missing or unusable, the engine never guesses: no answer about positions
  is not "flat", no answer to an order is not "rejected", and old bars are not a signal.
- Only one engine per symbol, magic number and log folder can run at a time.
- Every decision is appended to trading_logs/<symbol>_<YYYY-MM>.jsonl.
No LLM is involved anywhere on this path.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from . import data as D
from . import instruments
from .risk import RiskLimits, RiskManager
from .strategies import generate


@dataclass
class LiveConfig:
    symbol: str = "USDJPY"
    broker_symbol: str | None = None
    family: str = "ma_cross_trending"
    params: dict = field(default_factory=lambda: {"er_window": 120, "er_min": 0.15, "stop_atr": 3.0})
    magic: int = 20261126
    history_bars: int = 600
    log_dir: Path = Path("trading_logs")
    limits: RiskLimits = field(default_factory=RiskLimits)
    deviation_points: int = 20
    utc_offset_hours: float | None = None  # None = New York + 7 h rule
    min_bars: int = 300                    # fewer closed bars than this is a broken download
    max_spread_of_stop: float = 0.10       # no new entry while the spread exceeds 10% of the stop

    @property
    def name(self) -> str:
        return self.broker_symbol or self.symbol

    @property
    def tag(self) -> str:
        return f"forexlab {self.family}"[:31]


class NotDemoAccount(RuntimeError):
    pass


# --------------------------------------------------------------------------- state & log

def _state_path(cfg: LiveConfig) -> Path:
    return Path(cfg.log_dir) / f"{cfg.symbol}_{cfg.magic}_state.json"


def _backup_path(cfg: LiveConfig) -> Path:
    return _state_path(cfg).with_suffix(".bak")


def _read_state(path: Path, limits: RiskLimits) -> RiskManager:
    s = json.loads(path.read_text())
    rm = RiskManager(limits)
    rm.peak, rm.day_start, rm.week_start = float(s["peak"]), float(s["day_start"]), float(s["week_start"])
    rm.day = datetime.fromisoformat(s["day"]).date() if s["day"] else None
    rm.week = tuple(s["week"]) if s["week"] else None
    rm.halted_until = s["halted_until"]
    return rm


def load_risk(cfg: LiveConfig) -> RiskManager:
    """The saved risk state, or its backup. If files exist but none is readable, we no longer
    know whether a halt was in force, so trading stays halted until a human deletes them."""
    paths = [p for p in (_state_path(cfg), _backup_path(cfg)) if p.exists()]
    errors = {}
    for p in paths:
        try:
            rm = _read_state(p, cfg.limits)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            errors[p.name] = repr(exc)
            continue
        if errors:
            log_event(cfg, {"event": "state_recovered", "from": p.name, "errors": errors})
        return rm
    rm = RiskManager(cfg.limits)
    if paths:
        rm.halted_until = "forever"
        log_event(cfg, {"event": "state_lost", "errors": errors,
                        "note": "halted until a human reviews and deletes the state files"})
    return rm


def save_risk(cfg: LiveConfig, rm: RiskManager) -> None:
    """Write to a temporary file, then swap it in, so a crash cannot leave a half-written state."""
    p = _state_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump({"peak": rm.peak, "day_start": rm.day_start, "week_start": rm.week_start,
                   "day": rm.day.isoformat() if rm.day else None,
                   "week": list(rm.week) if rm.week else None,
                   "halted_until": rm.halted_until}, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if p.exists():
        try:
            _read_state(p, cfg.limits)
        except (ValueError, KeyError, TypeError, AttributeError):
            pass  # never replace a good backup with a damaged file
        else:
            os.replace(p, _backup_path(cfg))
    os.replace(tmp, p)


def stop_requested(cfg: LiveConfig) -> bool:
    # Windows hides extensions, so a file made in Notepad is easily STOP.txt.
    return any((Path(cfg.log_dir) / name).exists() for name in ("STOP", "STOP.txt"))


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def single_instance(cfg: LiveConfig):
    """Hold an operating-system lock, which is released even if the process is killed."""
    path = Path(cfg.log_dir) / f"{cfg.symbol}_{cfg.magic}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyRunning(f"Another engine for {cfg.symbol} (magic {cfg.magic}) is running: {path}") from exc
        yield


def log_event(cfg: LiveConfig, event: dict) -> dict:
    now = datetime.now(timezone.utc)
    event = {"ts": now.isoformat(timespec="seconds"), "symbol": cfg.symbol, "family": cfg.family,
             "params": cfg.params, "magic": cfg.magic, **event}
    p = Path(cfg.log_dir) / f"{cfg.symbol}_{now:%Y-%m}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(event, default=str) + "\n")
    return event


# --------------------------------------------------------------------------- MT5 helpers

def require_demo(mt5) -> object:
    acc = mt5.account_info()
    if acc is None:
        raise RuntimeError(f"No MT5 account info: {mt5.last_error()}")
    if acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise NotDemoAccount(f"Account {acc.login} on {acc.server} is not a DEMO account. "
                             "The forward-tester only runs on demo accounts (constitution rule 2).")
    return acc


def fetch_closed_bars(mt5, cfg: LiveConfig, now: pd.Timestamp) -> pd.DataFrame:
    """The last `history_bars` CLOSED H1 bars, in UTC. The forming bar is dropped by its time:
    before the first tick of a new hour, MT5's newest bar is already a closed one."""
    info = mt5.symbol_info(cfg.name)
    rates = mt5.copy_rates_from_pos(cfg.name, mt5.TIMEFRAME_H1, 0, cfg.history_bars + 1)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No bars for {cfg.name}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    idx = D.server_time_to_utc(pd.to_datetime(df["time"], unit="s"), cfg.utc_offset_hours)
    spread = df["spread"].to_numpy() * info.point
    out = pd.DataFrame(index=idx.rename("time"))
    for k in ("open", "high", "low", "close"):
        out[f"bid_{k}"] = df[k].to_numpy()
        out[f"ask_{k}"] = df[k].to_numpy() + spread
    out["volume"] = df["tick_volume"].astype(float).to_numpy()
    return out.loc[out.index < now.floor("h"), D.BAR_COLUMNS].iloc[-cfg.history_bars:]


def data_problem(bars: pd.DataFrame, cfg: LiveConfig, now: pd.Timestamp) -> str | None:
    """Why these bars must not produce a signal, or None if they are complete and current."""
    if len(bars) < cfg.min_bars:
        return f"only {len(bars)} closed bars (need {cfg.min_bars})"
    expected = now.floor("h") - pd.Timedelta(hours=1)
    if bars.index[-1] != expected:
        return f"last closed bar is {bars.index[-1]}, expected {expected}"
    return None


def our_positions(mt5, cfg: LiveConfig) -> list:
    positions = mt5.positions_get(symbol=cfg.name)
    if positions is None:  # an error; "no positions" is an empty tuple
        raise RuntimeError(f"MT5 did not return positions: {mt5.last_error()}")
    return [p for p in positions if p.magic == cfg.magic]


def _send(mt5, request: dict):
    """order_send, falling back through filling modes the broker may require. Only an explicit
    "unsupported filling mode" is retried: after no answer, the order may have been executed."""
    result = None
    for filling in (mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN):
        result = mt5.order_send({**request, "type_filling": filling})
        if result is None or result.retcode != 10030:  # 10030 = unsupported filling mode
            break
    return result


def _result(r) -> dict:
    if r is None:
        return {"retcode": None, "ok": False, "comment": "no answer from MT5, outcome unknown"}
    return {"retcode": r.retcode, "ok": r.retcode == 10009, "order": getattr(r, "order", None),
            "price": getattr(r, "price", None), "volume": getattr(r, "volume", None),
            "comment": getattr(r, "comment", None)}


def close_position(mt5, cfg: LiveConfig, pos, reason: str) -> dict:
    tick = mt5.symbol_info_tick(cfg.name)
    if tick is None:
        return {"action": "close", "reason": reason, "ticket": pos.ticket, "ok": False, "comment": "no price"}
    is_long = pos.type == mt5.POSITION_TYPE_BUY
    r = _send(mt5, {"action": mt5.TRADE_ACTION_DEAL, "symbol": cfg.name, "volume": pos.volume,
                    "type": mt5.ORDER_TYPE_SELL if is_long else mt5.ORDER_TYPE_BUY,
                    "position": pos.ticket, "price": tick.bid if is_long else tick.ask,
                    "deviation": cfg.deviation_points, "magic": cfg.magic, "comment": cfg.tag,
                    "type_time": mt5.ORDER_TIME_GTC})
    return {"action": "close", "reason": reason, "ticket": pos.ticket, **_result(r)}


def lots_for(rm: RiskManager, equity: float, stop_distance: float, price: float, info, inst) -> float:
    units = rm.size(equity, stop_distance, price, inst)
    lots = units / info.trade_contract_size
    step = info.volume_step
    lots = math.floor(lots / step + 1e-9) * step
    return round(min(lots, info.volume_max), 8)


def open_position(mt5, cfg: LiveConfig, rm: RiskManager, want: int, stop_d: float, inst) -> dict:
    info, tick, acc = mt5.symbol_info(cfg.name), mt5.symbol_info_tick(cfg.name), mt5.account_info()
    if info is None or tick is None or acc is None:
        return {"action": "open", "direction": want, "ok": False, "comment": "no price or account data"}
    spread = tick.ask - tick.bid
    if spread > cfg.max_spread_of_stop * stop_d:
        return {"action": "skip", "reason": f"spread {spread / inst.pip:.1f} pips is over "
                f"{cfg.max_spread_of_stop:.0%} of the {stop_d / inst.pip:.1f}-pip stop"}
    price = tick.ask if want > 0 else tick.bid
    lots = lots_for(rm, acc.equity, stop_d, price, info, inst)
    if lots < info.volume_min:
        return {"action": "skip", "reason": f"size {lots} below broker minimum {info.volume_min}"}
    sl = round(price - want * stop_d, info.digits)
    r = _send(mt5, {"action": mt5.TRADE_ACTION_DEAL, "symbol": cfg.name, "volume": lots,
                    "type": mt5.ORDER_TYPE_BUY if want > 0 else mt5.ORDER_TYPE_SELL,
                    "price": price, "sl": sl, "deviation": cfg.deviation_points,
                    "magic": cfg.magic, "comment": cfg.tag, "type_time": mt5.ORDER_TIME_GTC})
    return {"action": "open", "direction": want, "lots": lots, "sl": sl,
            "stop_distance": stop_d, "spread_pips": round(spread / inst.pip, 2), **_result(r)}


# --------------------------------------------------------------------------- one cycle

def run_once(mt5, cfg: LiveConfig, now: pd.Timestamp | None = None,
             signal_fn: Callable = generate) -> dict:
    now = now or pd.Timestamp.now(tz="UTC")
    inst = instruments.get(cfg.symbol)
    acc = require_demo(mt5)

    # The kill switch comes first, so no problem with state, bars or equity can block it.
    if stop_requested(cfg):
        actions = [close_position(mt5, cfg, p, "kill_switch") for p in our_positions(mt5, cfg)]
        left = len(our_positions(mt5, cfg))
        return log_event(cfg, {"event": "stop_failed" if left else "stopped", "equity": acc.equity,
                               "positions_left": left, "actions": actions})

    if not (math.isfinite(acc.equity) and acc.equity > 0):
        raise RuntimeError(f"Unusable equity reading: {acc.equity}")
    positions = our_positions(mt5, cfg)
    pos = positions[0] if positions else None
    have = 0 if pos is None else (1 if pos.type == mt5.POSITION_TYPE_BUY else -1)
    position_before = have

    rm = load_risk(cfg)
    if rm.day is None:
        rm.start(acc.equity, now)
    rm.on_new_bar(acc.equity, now)
    breach = rm.check(acc.equity, now)
    save_risk(cfg, rm)  # before any order, so a failed close cannot lose a halt

    actions = []
    if breach or rm.halted_until or len(positions) > 1:
        reason = breach or (f"halted:{rm.halted_until}" if rm.halted_until else "duplicate_positions")
        actions += [close_position(mt5, cfg, p, reason) for p in positions]

    # Risk exits above do not need price history. Everything below does.
    bars = fetch_closed_bars(mt5, cfg, now)
    problem = data_problem(bars, cfg, now)
    want, stop_d = None, None
    if problem is None:
        signal, stop = signal_fn(cfg.family, bars, cfg.params)
        want, stop_d = int(signal.iloc[-1]), float(stop.iloc[-1])
        if not actions and pos is not None and want != have:
            actions.append(close_position(mt5, cfg, pos, "signal"))
        if want != 0 and rm.can_trade() and len(positions) <= 1 and not our_positions(mt5, cfg):
            actions.append(open_position(mt5, cfg, rm, want, stop_d, inst))
    return log_event(cfg, {
        "event": "bar", "bar_time": str(bars.index[-1]) if len(bars) else None,
        "bar_close_bid": float(bars["bid_close"].iloc[-1]) if len(bars) else None,
        "data_problem": problem, "signal": want, "position_before": position_before,
        "equity": acc.equity, "balance": acc.balance,
        "risk": {"halted_until": rm.halted_until, "breach": breach,
                 "peak": rm.peak, "day_start": rm.day_start},
        "actions": actions,
    })


# --------------------------------------------------------------------------- loop

RETRY_S, MAX_RETRIES, STOP_POLL_S = 60, 3, 5


def needs_retry(event: dict, now: pd.Timestamp) -> bool:
    """Whether to try again this hour. Each attempt re-reads positions, so it cannot double up."""
    if event["event"] in ("error", "stop_failed"):
        return True
    if any(a.get("ok") is False for a in event.get("actions", ())):
        return True
    return bool(event.get("data_problem")) and now.weekday() < 5  # no new bars at weekends


def wait(cfg: LiveConfig, seconds: float, sleep: Callable = time.sleep) -> None:
    """Sleep, but return early if the kill switch appears."""
    end = time.time() + seconds
    while (left := end - time.time()) > 0 and not stop_requested(cfg):
        sleep(min(STOP_POLL_S, left))


def run_forever(cfg: LiveConfig, terminal_path: str | None = None, delay_s: int = 20) -> None:
    """Wake shortly after every UTC hour, run one cycle, repeat. Errors are logged, not fatal,
    except a non-demo account or a second engine, which stop the process."""
    import MetaTrader5 as mt5  # type: ignore

    with single_instance(cfg):
        retries = 0
        while True:
            ok = mt5.initialize(path=terminal_path, timeout=120_000) if terminal_path else mt5.initialize(timeout=120_000)
            try:
                if not ok:
                    ev = log_event(cfg, {"event": "error", "error": f"initialize failed: {mt5.last_error()}"})
                else:
                    ev = run_once(mt5, cfg)
                    print(json.dumps(ev, default=str), flush=True)
                    if ev.get("event") == "stopped":
                        return
            except NotDemoAccount as exc:
                log_event(cfg, {"event": "refused", "error": str(exc)})
                raise
            except Exception as exc:  # keep running; positions are protected by server-side stops
                ev = log_event(cfg, {"event": "error", "error": repr(exc)})
            finally:
                mt5.shutdown()
            if stop_requested(cfg) and ev["event"] in ("error", "stop_failed"):  # keep trying until flat
                time.sleep(RETRY_S)
            elif retries < MAX_RETRIES and needs_retry(ev, pd.Timestamp.now(tz="UTC")):
                retries += 1
                wait(cfg, RETRY_S)
            else:
                retries = 0
                wait(cfg, 3600 - time.time() % 3600 + delay_s)
