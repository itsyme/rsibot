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


def test_config_loads_single_9pct_trail_arm_and_expanded_universe():
    cfg = load_config("config.yaml")
    assert cfg.symbols == ["SPY", "QQQ", "IWM", "EFA", "GLD", "TLT", "DBC", "UUP"]
    assert len(cfg.arms) == 1
    arm = cfg.arms[0]
    assert arm.name == "floor40_ceil70_trail9"
    assert arm.rsi_oversold == 40.0 and arm.rsi_overbought == 70.0
    assert arm.ceiling_exit_mode == "trail_on_ceiling"
    assert arm.ceiling_stop_pct == 0.09


def test_trailing_stop_on_ceiling_and_persistence(tmp_path):
    # 9% trailing stop on ceiling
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
    assert len(day1) == 1
    assert day1[0].open_positions == 1

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert list(persisted["arms"].keys()) == ["floor40_ceil70_trail9"]
    assert persisted["arms"]["floor40_ceil70_trail9"]["ceiling_stop_pct"] == 0.09
