"""Tests for the 11 Floor 40/70 arms (baseline + trailing stop % + cross-under RSI levels)."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.arms import run_all_arms
from bot.broker import MarketClock
from bot.config import BotConfig, RiskConfig, StrategyConfig, load_config
from bot.strategy import evaluate_ceiling_exit


def _open_clock() -> MarketClock:
    now = datetime.now(timezone.utc)
    return MarketClock(timestamp=now, is_open=True, next_open=now, next_close=now + timedelta(minutes=10))


def _bars(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_config_loads_pos4_and_recovery_arms():
    cfg = load_config("config.yaml")
    assert cfg.symbols == [
        "SPY", "QQQ", "IWM", "EFA", "GLD", "TLT", "DBC", "UUP",
        "XLK", "XLF", "XLV", "XLE", "XLI", "XLP", "VNQ", "EEM",
    ]
    assert cfg.risk.stop_loss_pct == 0.03
    assert cfg.risk.max_open_positions == 4
    assert cfg.risk.position_size_pct == 0.25
    assert [a.name for a in cfg.arms] == ["pos_4", "pos_4_recovery"]
    assert [a.require_rsi_recovery for a in cfg.arms] == [False, True]
    assert all(a.max_open_positions == 4 and a.position_size_pct == 0.25 and a.ceiling_stop_pct == 0.09 for a in cfg.arms)


def test_trailing_stop_on_ceiling_and_persistence(tmp_path):
    cfg_t9 = StrategyConfig(
        mode="mean_reversion", rsi_overbought=70.0, ceiling_exit_mode="trail_on_ceiling", ceiling_stop_pct=0.09
    )
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_t9, price=100.0, rsi=71.0, trend_sma=90.0)
    assert ex is False and trig is True and peak == 100.0
    ex, _, trig, peak = evaluate_ceiling_exit(
        cfg_t9, price=92.0, rsi=62.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is False
    ex, reason, _, _ = evaluate_ceiling_exit(
        cfg_t9, price=90.5, rsi=58.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is True and "9% trailing stop" in reason

    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.25, max_open_positions=4, stop_loss_pct=0.03, trailing_stop_pct=0.0),
    )

    dip = [100.0] * 10 + [98.0, 96.0, 94.0, 92.0, 90.0]
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    # Day 1: RSI is falling below 40 -> pos_4 buys immediately, pos_4_recovery waits
    day1 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-03",
        bars_override={"SPY": _bars(dip)},
        clock_override=_open_clock(),
    )
    by1 = {s.arm.name: s for s in day1}
    assert by1["pos_4"].open_positions == 1
    assert 7_400.0 <= by1["pos_4"].cash <= 7_600.0  # ~25% allocated
    assert by1["pos_4_recovery"].open_positions == 0

    # Day 2: price bounces slightly (RSI turns up from <= 40) -> pos_4_recovery enters
    day2 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-04",
        bars_override={"SPY": _bars(dip + [91.5])},
        clock_override=_open_clock(),
    )
    by2 = {s.arm.name: s for s in day2}
    assert by2["pos_4"].open_positions == 1
    assert by2["pos_4_recovery"].open_positions == 1

    # Day 3: sharp drop triggers 3% base stop-loss on both arms
    day3 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-05",
        bars_override={"SPY": _bars(dip + [91.5, 86.5])},
        clock_override=_open_clock(),
    )
    assert all(s.open_positions == 0 for s in day3)
