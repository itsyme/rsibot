"""Tests for the 12 arms (4 base x 3 ceiling exit modes) and single-JSON persistence."""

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


def test_config_loads_twelve_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 12
    assert sum(1 for a in cfg.arms if a.ceiling_exit_mode == "immediate") == 4
    assert sum(1 for a in cfg.arms if a.ceiling_exit_mode == "trail_on_ceiling" and a.ceiling_stop_pct == 0.02) == 4
    assert sum(1 for a in cfg.arms if a.ceiling_exit_mode == "cross_under") == 4


def test_ceiling_exit_state_machines():
    # 1. Immediate exits as soon as RSI >= 75
    cfg_imm = StrategyConfig(mode="mean_reversion", rsi_overbought=75.0, ceiling_exit_mode="immediate")
    ex, _, _, _ = evaluate_ceiling_exit(cfg_imm, price=110.0, rsi=76.0, trend_sma=100.0)
    assert ex is True

    # 2. 2% trailing stop on ceiling: arms at RSI >= 75, rides rally, exits on 2% pullback from peak
    cfg_trail = StrategyConfig(
        mode="mean_reversion", rsi_overbought=75.0, ceiling_exit_mode="trail_on_ceiling", ceiling_stop_pct=0.02
    )
    # Day A: hits ceiling at $110 -> arms, does NOT sell yet
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_trail, price=110.0, rsi=76.0, trend_sma=100.0)
    assert ex is False and trig is True and peak == 110.0
    # Day B: rallies to $115 -> peak ratchets up, still holds
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_trail, price=115.0, rsi=78.0, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak)
    assert ex is False and peak == 115.0
    # Day C: pulls back >2% from $115 (<= $112.70) -> SELL!
    ex, reason, _, _ = evaluate_ceiling_exit(cfg_trail, price=112.50, rsi=72.0, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak)
    assert ex is True and "2% trailing stop" in reason

    # 3. Cross-under: arms at RSI >= 75, holds while RSI > 75, sells when RSI drops back <= 75
    cfg_cu = StrategyConfig(mode="mean_reversion", rsi_overbought=75.0, ceiling_exit_mode="cross_under")
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_cu, price=110.0, rsi=76.0, trend_sma=100.0)
    assert ex is False and trig is True
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_cu, price=114.0, rsi=79.0, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak)
    assert ex is False and trig is True
    ex, reason, _, _ = evaluate_ceiling_exit(cfg_cu, price=113.0, rsi=74.5, trend_sma=100.0, ceiling_triggered=trig, ceiling_peak=peak)
    assert ex is True and "crossed back down" in reason


def test_twelve_arms_diverge_on_ceiling_and_persist_in_json(tmp_path):
    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5, stop_loss_pct=0.0, trailing_stop_pct=0.0),
    )

    # Day 1: Dip -> all 12 arms BUY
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
    assert len(day1) == 12
    assert all(s.open_positions == 1 for s in day1)

    # Day 2: Strong rally pushes RSI(5) > 75 -> immediate arms SELL; trail2 & crossunder arms ARM and HOLD!
    rally = dip + [96.0, 102.0, 108.0, 114.0]
    day2 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-04",
        bars_override={"SPY": _bars(rally)},
        clock_override=_open_clock(),
    )
    by_name = {s.arm.name: s for s in day2}
    assert by_name["floor40_ceil75"].open_positions == 0
    assert by_name["floor40_ceil75_trail2"].open_positions == 1
    assert by_name["floor40_ceil75_crossunder"].open_positions == 1

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert persisted["arms"]["floor40_ceil75_trail2"]["holdings"]["SPY"]["ceiling_triggered"] is True
    assert persisted["arms"]["floor40_ceil75_trail2"]["holdings"]["SPY"]["ceiling_peak"] == 114.0
    assert persisted["arms"]["floor40_ceil75_crossunder"]["holdings"]["SPY"]["ceiling_triggered"] is True
