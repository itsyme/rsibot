"""Tests for the 8 arms (top 4 + 4 earnings-blackout twins) and single-JSON persistence."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.arms import run_all_arms
from bot.broker import MarketClock
from bot.config import BotConfig, RiskConfig, StrategyConfig, load_config
from bot.earnings import is_in_earnings_season


def _open_clock() -> MarketClock:
    now = datetime.now(timezone.utc)
    return MarketClock(timestamp=now, is_open=True, next_open=now, next_close=now + timedelta(minutes=10))


def _bars(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_earnings_season_calendar():
    assert is_in_earnings_season("2025-01-20") is True
    assert is_in_earnings_season("2025-04-22") is True
    assert is_in_earnings_season("2025-07-30") is True
    assert is_in_earnings_season("2025-10-28") is True
    assert is_in_earnings_season("2025-03-03") is False
    assert is_in_earnings_season("2025-06-10") is False
    assert is_in_earnings_season("2025-09-15") is False
    assert is_in_earnings_season("2025-12-10") is False


def test_config_loads_eight_paired_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 8
    standard = [a for a in cfg.arms if not a.pause_during_earnings]
    no_earn = [a for a in cfg.arms if a.pause_during_earnings]
    assert len(standard) == 4
    assert len(no_earn) == 4
    assert [(a.rsi_oversold, a.rsi_overbought) for a in standard] == [
        (40.0, 75.0),
        (45.0, 75.0),
        (40.0, 70.0),
        (45.0, 70.0),
    ]
    assert [(a.rsi_oversold, a.rsi_overbought) for a in no_earn] == [
        (40.0, 75.0),
        (45.0, 75.0),
        (40.0, 70.0),
        (45.0, 70.0),
    ]


def test_earnings_blackout_pauses_only_no_earnings_arms(tmp_path):
    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5, stop_loss_pct=0.0, trailing_stop_pct=0.0),
    )

    # Sharp dip -> RSI(5) < 40 on an earnings-season date (Apr 22)
    dip = [100.0] * 10 + [98.0, 96.0, 94.0, 92.0, 90.0]
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    res = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-04-22",  # Inside Q1 earnings season
        bars_override={"SPY": _bars(dip)},
        clock_override=_open_clock(),
    )
    assert len(res) == 8
    for s in res:
        if s.arm.pause_during_earnings:
            assert s.open_positions == 0
            assert s.actions == []
        else:
            assert s.open_positions == 1
            assert len(s.actions) == 1

    # Next trading day outside earnings season (Jun 10): no_earnings arms resume trading
    res_post = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-06-10",
        bars_override={"SPY": _bars(dip)},
        clock_override=_open_clock(),
    )
    assert all(s.open_positions == 1 for s in res_post)

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert len(persisted["arms"]) == 8
    assert persisted["arms"]["floor40_ceil75"]["holdings"]["SPY"]["entry_date"] == "2025-04-22"
    assert persisted["arms"]["floor40_ceil75_no_earnings"]["holdings"]["SPY"]["entry_date"] == "2025-06-10"
