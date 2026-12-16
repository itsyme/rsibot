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


def test_config_loads_eleven_floor40_ceil70_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 11
    assert all(a.rsi_oversold == 40.0 and a.rsi_overbought == 70.0 for a in cfg.arms)
    trails = [a.ceiling_stop_pct for a in cfg.arms if a.ceiling_exit_mode == "trail_on_ceiling"]
    cross_unders = [a.ceiling_crossunder_rsi for a in cfg.arms if a.ceiling_exit_mode == "cross_under"]
    assert trails == [0.01, 0.02, 0.03, 0.05, 0.07]
    assert cross_unders == [70.0, 65.0, 60.0, 55.0, 50.0]


def test_custom_cross_under_level_and_trailing_stop():
    # Custom cross-under at 60 after arming at 70
    cfg_cu60 = StrategyConfig(
        mode="mean_reversion",
        rsi_overbought=70.0,
        ceiling_exit_mode="cross_under",
        ceiling_crossunder_rsi=60.0,
    )
    # Day 1: hits 72 -> arms, holds
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_cu60, price=110.0, rsi=72.0, trend_sma=100.0)
    assert ex is False and trig is True
    # Day 2: dips to 63 -> still above 60, holds!
    ex, _, trig, peak = evaluate_ceiling_exit(
        cfg_cu60, price=109.0, rsi=63.0, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is False and trig is True
    # Day 3: drops to 59 -> <= 60, SELL!
    ex, reason, _, _ = evaluate_ceiling_exit(
        cfg_cu60, price=107.0, rsi=59.0, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is True and "60.0" in reason

    # 3% trailing stop on ceiling
    cfg_t3 = StrategyConfig(
        mode="mean_reversion", rsi_overbought=70.0, ceiling_exit_mode="trail_on_ceiling", ceiling_stop_pct=0.03
    )
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_t3, price=100.0, rsi=71.0, trend_sma=90.0)
    assert ex is False and trig is True and peak == 100.0
    # 2% dip -> holds (under 3% stop)
    ex, _, trig, peak = evaluate_ceiling_exit(
        cfg_t3, price=98.0, rsi=68.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is False
    # 3.5% dip -> SELL!
    ex, reason, _, _ = evaluate_ceiling_exit(
        cfg_t3, price=96.5, rsi=64.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is True and "3% trailing stop" in reason


def test_eleven_arms_persist_in_single_json(tmp_path):
    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5, stop_loss_pct=0.0, trailing_stop_pct=0.0),
    )

    dip = [100.0] * 10 + [98.0, 96.0, 94.0, 92.0, 90.0]
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    day1 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-03",
        bars_override={"SPY": _bars(dip)},
        clock_override=_open_clock(),
    )
    assert len(day1) == 11
    assert all(s.open_positions == 1 for s in day1)

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert len(persisted["arms"]) == 11
    assert persisted["arms"]["floor40_ceil70_cu55"]["ceiling_crossunder_rsi"] == 55.0
    assert persisted["arms"]["floor40_ceil70_trail5"]["ceiling_stop_pct"] == 0.05
