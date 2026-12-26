"""Demo forward-tester against a fake MetaTrader5 module (no terminal needed)."""

import types

import numpy as np
import pandas as pd
import pytest

from forexlab import live as L
from forexlab.risk import RiskLimits


NOW = pd.Timestamp("2026-07-01 10:00", tz="UTC")
HOUR = pd.Timedelta(hours=1)


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL = 0, 2
    TIMEFRAME_H1 = 16385
    POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    TRADE_ACTION_DEAL = 1
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    ORDER_TIME_GTC = 0

    def __init__(self, demo=True, equity=10_000.0, fillings_ok=(1,)):
        self.trade_mode = 0 if demo else 2
        self.equity = equity
        self.positions = []
        self.orders = []
        self.fillings_ok = fillings_ok
        self.now = NOW
        n = 600
        t0 = int(pd.Timestamp("2026-06-01").timestamp())
        close = 150 + np.cumsum(np.full(n, 0.01))  # steady uptrend -> long signal
        self.rates = np.zeros(n, dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                                        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4")])
        self.rates["time"] = t0 + 3600 * np.arange(n)
        self.rates["open"] = close - 0.01
        self.rates["high"] = close + 0.02
        self.rates["low"] = close - 0.03
        self.rates["close"] = close
        self.rates["tick_volume"] = 100
        self.rates["spread"] = 10

    def account_info(self):
        return types.SimpleNamespace(login=1, server="Fake-Demo", trade_mode=self.trade_mode,
                                     equity=self.equity, balance=self.equity)

    def last_error(self):
        return (0, "ok")

    def symbol_info(self, name):
        return types.SimpleNamespace(point=0.001, digits=3, trade_contract_size=100_000,
                                     volume_step=0.01, volume_min=0.01, volume_max=100.0)

    def symbol_info_tick(self, name):
        c = float(self.rates["close"][-1])
        return types.SimpleNamespace(bid=c, ask=c + 0.01)

    def copy_rates_from_pos(self, name, tf, start, count):
        """Newest bar last; position 0 is the bar of the current hour (still forming)."""
        out = self.rates.copy()
        out["time"] += int(self.now.floor("h").timestamp()) - out["time"][-1]
        end = len(out) - start
        return out[max(0, end - count):end]

    def positions_get(self, symbol=None):
        return tuple(self.positions)

    def order_send(self, req):
        self.orders.append(req)
        if req["type_filling"] not in self.fillings_ok:
            return types.SimpleNamespace(retcode=10030)
        if "position" in req:
            self.positions = [p for p in self.positions if p.ticket != req["position"]]
        else:
            self.positions.append(types.SimpleNamespace(
                ticket=len(self.orders), magic=req["magic"], volume=req["volume"],
                type=self.POSITION_TYPE_BUY if req["type"] == self.ORDER_TYPE_BUY else self.POSITION_TYPE_SELL))
        return types.SimpleNamespace(retcode=10009, order=len(self.orders), price=req["price"],
                                     volume=req["volume"], comment="done")


def sig_fn(value, stop=0.5):
    def fn(family, bars, params):
        return (pd.Series(value, index=bars.index), pd.Series(stop, index=bars.index))
    return fn


def run(mt5, cfg, now, signal_fn=L.generate):
    """One cycle with the fake broker's clock and the engine's clock in step."""
    mt5.now = now
    return L.run_once(mt5, cfg, now, signal_fn)


@pytest.fixture
def cfg(tmp_path):
    return L.LiveConfig(log_dir=tmp_path, utc_offset_hours=0)


def test_refuses_real_account(cfg):
    with pytest.raises(L.NotDemoAccount):
        run(FakeMT5(demo=False), cfg, NOW, sig_fn(1))


def test_opens_with_risk_sized_lots_and_server_stop(cfg):
    mt5 = FakeMT5(fillings_ok=(2,))  # broker only accepts RETURN filling
    ev = run(mt5, cfg, NOW, sig_fn(1, stop=0.5))
    op = [a for a in ev["actions"] if a["action"] == "open"][0]
    assert op["ok"] and op["direction"] == 1
    # 0.25% of 10k = $25 risk; 0.5 JPY stop at ~156 USDJPY -> ~7,800 units -> 0.07 lots
    price = mt5.symbol_info_tick("USDJPY").ask
    expected_units = 25 / (0.5 / price)
    assert op["lots"] == pytest.approx(np.floor(expected_units / 100_000 / 0.01) * 0.01)
    assert op["sl"] == pytest.approx(round(price - 0.5, 3))
    assert mt5.orders[-1]["sl"] == op["sl"] and mt5.orders[-1]["magic"] == cfg.magic
    assert (cfg.log_dir / f"USDJPY_{pd.Timestamp.now():%Y-%m}.jsonl").exists()


def test_closes_on_signal_flip_and_reverses(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    ev = run(mt5, cfg, NOW + pd.Timedelta(hours=1), sig_fn(-1))
    kinds = [(a["action"], a.get("reason"), a.get("direction")) for a in ev["actions"]]
    assert kinds == [("close", "signal", None), ("open", None, -1)]
    assert len(mt5.positions) == 1 and mt5.positions[0].type == mt5.POSITION_TYPE_SELL


def test_holds_when_signal_unchanged(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    ev = run(mt5, cfg, NOW + pd.Timedelta(hours=1), sig_fn(1))
    assert ev["actions"] == [] and ev["position_before"] == 1


def test_ignores_other_magic_numbers(cfg):
    mt5 = FakeMT5()
    mt5.positions.append(types.SimpleNamespace(ticket=999, magic=1, volume=1.0, type=1))
    ev = run(mt5, cfg, NOW, sig_fn(0))
    assert ev["actions"] == [] and any(p.ticket == 999 for p in mt5.positions)


def test_stop_file_flattens(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    (cfg.log_dir / "STOP").touch()
    ev = run(mt5, cfg, NOW + pd.Timedelta(hours=1), sig_fn(1))
    assert ev["event"] == "stopped" and ev["actions"][0]["reason"] == "kill_switch"
    assert mt5.positions == []


def test_skips_below_broker_minimum(cfg):
    mt5 = FakeMT5(equity=100.0)
    ev = run(mt5, cfg, NOW, sig_fn(1, stop=5.0))
    assert ev["actions"][0]["action"] == "skip" and mt5.positions == []


def test_daily_loss_halts_and_survives_restart(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.equity = 9_880.0  # -1.2% on the day
    ev = run(mt5, cfg, NOW + pd.Timedelta(hours=1), sig_fn(1))
    assert ev["risk"]["breach"] == "daily_loss" and ev["actions"][0]["action"] == "close"
    assert mt5.positions == []
    # New process, same day: still halted, no new trade.
    ev = run(mt5, cfg, NOW + pd.Timedelta(hours=2), sig_fn(1))
    assert ev["risk"]["halted_until"] == "day" and ev["actions"] == []
    # Next day the halt lifts.
    ev = run(mt5, cfg, NOW + pd.Timedelta(days=1), sig_fn(1))
    assert ev["risk"]["halted_until"] is None and ev["actions"][0]["action"] == "open"


def test_max_drawdown_is_permanent(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.equity = 9_400.0
    run(mt5, cfg, NOW + pd.Timedelta(hours=1), sig_fn(1))
    ev = run(mt5, cfg, NOW + pd.Timedelta(days=10), sig_fn(1))
    assert ev["risk"]["halted_until"] == "forever" and mt5.positions == []


def test_real_strategy_runs_on_fake_bars(cfg):
    mt5 = FakeMT5()
    ev = run(mt5, cfg, NOW)  # real ma_cross_trending on a steady uptrend
    assert ev["signal"] == 1 and ev["actions"][0]["action"] == "open"


# ------------------------------------------------------------- failure handling

def opened(ev):
    return [a for a in ev["actions"] if a["action"] == "open"]


def test_missing_position_list_is_an_error_not_flat(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.positions_get = lambda symbol=None: None
    for h in (1, 2, 3):
        with pytest.raises(RuntimeError, match="positions"):
            run(mt5, cfg, NOW + h * HOUR, sig_fn(1))
    assert len(mt5.positions) == 1 and len(mt5.orders) == 1


def test_order_without_an_answer_is_not_sent_again(cfg):
    mt5 = FakeMT5()
    send = mt5.order_send
    mt5.order_send = lambda req: send(req) and None  # executed, but the reply is lost
    ev = run(mt5, cfg, NOW, sig_fn(1))
    assert len(mt5.positions) == 1 and ev["actions"][0]["ok"] is False
    assert L.needs_retry(ev, NOW)
    assert opened(run(mt5, cfg, NOW, sig_fn(1))) == [] and len(mt5.positions) == 1


def test_duplicate_positions_are_flattened_before_trading_again(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.positions.append(types.SimpleNamespace(ticket=77, magic=cfg.magic, volume=0.01, type=1))
    ev = run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert [a["reason"] for a in ev["actions"]] == ["duplicate_positions"] * 2 and mt5.positions == []
    assert len(opened(run(mt5, cfg, NOW + 2 * HOUR, sig_fn(1)))) == 1


@pytest.mark.parametrize("name", ["STOP", "STOP.txt"])
def test_stop_closes_every_position_even_with_broken_state(cfg, name):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.positions.append(types.SimpleNamespace(ticket=77, magic=cfg.magic, volume=0.01, type=0))
    L._state_path(cfg).write_text("")
    mt5.equity = 0.0
    (cfg.log_dir / name).touch()
    ev = run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert ev["event"] == "stopped" and mt5.positions == []


def test_stop_is_not_reported_done_while_a_position_is_open(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    (cfg.log_dir / "STOP").touch()
    mt5.symbol_info_tick = lambda name: None
    ev = run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert ev["event"] == "stop_failed" and ev["positions_left"] == 1 and L.needs_retry(ev, NOW)


def test_damaged_state_falls_back_to_backup(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.equity = 9_400.0  # max drawdown: permanent halt
    run(mt5, cfg, NOW + HOUR, sig_fn(1))
    run(mt5, cfg, NOW + 2 * HOUR, sig_fn(1))
    L._state_path(cfg).write_text("")
    for h in (3, 4, 5):
        ev = run(mt5, cfg, NOW + h * HOUR, sig_fn(1))
        assert ev["risk"]["halted_until"] == "forever" and ev["actions"] == []


def test_unreadable_state_and_backup_halt_trading(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    for p in (L._state_path(cfg), L._backup_path(cfg)):
        p.write_text('{"peak": 100')
    ev = run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert ev["risk"]["halted_until"] == "forever" and mt5.positions == []
    assert '"state_lost"' in next(cfg.log_dir.glob("*.jsonl")).read_text()


def test_halt_is_saved_when_the_close_fails(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    tick, mt5.symbol_info_tick = mt5.symbol_info_tick, lambda name: None
    mt5.equity = 9_890.0  # -1.1% on the day
    run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert len(mt5.positions) == 1
    mt5.symbol_info_tick, mt5.equity = tick, 9_905.0  # back above the limit
    ev = run(mt5, cfg, NOW + 2 * HOUR, sig_fn(1))
    assert ev["actions"][0]["reason"] == "halted:day" and mt5.positions == []


def test_risk_halt_closes_without_price_history(cfg):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.equity = 9_400.0
    mt5.copy_rates_from_pos = lambda *a: None
    with pytest.raises(RuntimeError):
        run(mt5, cfg, NOW + HOUR, sig_fn(1))
    assert mt5.positions == [] and L.load_risk(cfg).halted_until == "forever"


@pytest.mark.parametrize("equity", [0.0, float("nan")])
def test_unusable_equity_reading_does_not_halt(cfg, equity):
    mt5 = FakeMT5()
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.equity = equity
    with pytest.raises(RuntimeError, match="equity"):
        run(mt5, cfg, NOW + HOUR, sig_fn(1))
    mt5.equity = 10_000.0
    assert run(mt5, cfg, NOW + 2 * HOUR, sig_fn(1))["risk"]["halted_until"] is None
    assert len(mt5.positions) == 1


def test_old_or_short_history_neither_opens_nor_closes(cfg):
    mt5 = FakeMT5()
    mt5.now = NOW - 240 * HOUR
    ev = L.run_once(mt5, cfg, NOW, sig_fn(1))  # broker's newest bar is 10 days old
    assert ev["data_problem"] and ev["signal"] is None and ev["actions"] == []
    run(mt5, cfg, NOW, sig_fn(1))
    mt5.rates = mt5.rates[-60:]
    ev = run(mt5, cfg, NOW + HOUR, sig_fn(-1))
    assert "only 59" in ev["data_problem"] and ev["actions"] == [] and len(mt5.positions) == 1


def test_uses_the_bar_that_just_closed_before_the_first_tick_of_the_hour(cfg):
    mt5 = FakeMT5()
    assert run(mt5, cfg, NOW, sig_fn(0))["bar_time"].startswith("2026-07-01 09:00")
    mt5.now = NOW - HOUR  # no 10:00 bar yet, so MT5's newest bar is the closed 09:00 one
    ev = L.run_once(mt5, cfg, NOW, sig_fn(0))
    assert ev["bar_time"].startswith("2026-07-01 09:00") and ev["data_problem"] is None


def test_wide_spread_blocks_entry_but_not_exit(cfg):
    mt5 = FakeMT5()
    tick = mt5.symbol_info_tick

    def wide(name):
        t = tick(name)
        return types.SimpleNamespace(bid=t.bid, ask=t.bid + 0.20)
    mt5.symbol_info_tick = wide
    ev = run(mt5, cfg, NOW, sig_fn(1, stop=0.32))
    assert ev["actions"][0]["action"] == "skip" and "20.0 pips" in ev["actions"][0]["reason"]
    mt5.symbol_info_tick = tick
    run(mt5, cfg, NOW + HOUR, sig_fn(1, stop=0.32))
    assert len(mt5.positions) == 1
    mt5.symbol_info_tick = wide
    run(mt5, cfg, NOW + 2 * HOUR, sig_fn(0))
    assert mt5.positions == []


def test_second_engine_is_refused_until_the_first_ends(cfg):
    with L.single_instance(cfg):
        with pytest.raises(L.AlreadyRunning):
            with L.single_instance(cfg):
                pass
    with L.single_instance(cfg):
        pass


def test_wait_ends_when_stop_appears(cfg):
    naps = []

    def nap(s):
        naps.append(s)
        (cfg.log_dir / "STOP").touch()
    L.wait(cfg, 3600, sleep=nap)
    assert naps == [L.STOP_POLL_S]


def test_loop_retries_then_waits_for_the_next_hour_and_obeys_stop(cfg, monkeypatch):
    mt5 = FakeMT5()
    mt5.initialize = lambda **k: True
    mt5.shutdown = lambda: None
    monkeypatch.setitem(__import__("sys").modules, "MetaTrader5", mt5)
    calls, waits = [], []

    def cycle(m, c):
        calls.append(1)
        if L.stop_requested(c):
            return {"event": "stopped"}
        raise RuntimeError("IPC timeout")

    def fake_wait(c, s):
        waits.append(s)
        if len(waits) == 4:
            (c.log_dir / "STOP").touch()
    monkeypatch.setattr(L, "run_once", cycle)
    monkeypatch.setattr(L, "wait", fake_wait)
    L.run_forever(cfg)
    assert waits[:3] == [L.RETRY_S] * 3 and waits[3] > 0 and len(waits) == 4 and len(calls) == 5
