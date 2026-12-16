"""Tests for the 6 asymmetrical floor/ceiling arms and single-JSON persistence."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.arms import run_all_arms
from bot.broker import MarketClock
from bot.config import BotConfig, RiskConfig, StrategyConfig, load_config


def _open_clock() -> MarketClock:
    now = datetime.now(timezone.utc)
    return MarketClock(timestamp=now, is_open=True, next_open=now, next_close=now + timedelta(minutes=10))


def _bars(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_config_loads_ten_asymmetrical_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 10
    floor_40 = [a for a in cfg.arms if a.rsi_oversold == 40.0]
    floor_45 = [a for a in cfg.arms if a.rsi_oversold == 45.0]
    assert len(floor_40) == 5
    assert len(floor_45) == 5
    assert [a.rsi_overbought for a in floor_40] == [55.0, 60.0, 65.0, 70.0, 75.0]
    assert [a.rsi_overbought for a in floor_45] == [55.0, 60.0, 65.0, 70.0, 75.0]


def test_ten_arms_diverge_on_ceilings_and_persist_in_single_json(tmp_path):
    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5, stop_loss_pct=0.0, trailing_stop_pct=0.0),
    )

    # Day 1: Dip pushes RSI(5) below 40 -> all 10 arms BUY
    base = [100.0] * 10 + [98.0, 96.0, 94.0, 92.0, 90.0]
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    day1 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-03",
        bars_override={"SPY": _bars(base)},
        clock_override=_open_clock(),
    )
    assert len(day1) == 10
    assert all(s.open_positions == 1 for s in day1)
    assert dash_html.exists()
    html_text = dash_html.read_text(encoding="utf-8")
    assert "__ARMS_DATA__" not in html_text
    assert "Floor 40 / Ceil 55" in html_text
    assert "Floor 45 / Ceil 75" in html_text

    # Day 2: Moderate bounce pushes RSI(5) between 60 and 70 -> ceil 55/60 arms SELL, ceil 75 arms HOLD!
    day2_series = base + [95.0, 99.0]
    day2 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-04",
        bars_override={"SPY": _bars(day2_series)},
        clock_override=_open_clock(),
    )
    by_name = {s.arm.name: s for s in day2}
    assert by_name["floor40_ceil55"].open_positions == 0
    assert by_name["floor45_ceil55"].open_positions == 0
    assert by_name["floor40_ceil75"].open_positions == 1
    assert by_name["floor45_ceil75"].open_positions == 1

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert persisted["last_run_date"] == "2025-03-04"
    assert len(persisted["arms"]) == 10
    assert len(persisted["arms"]["floor40_ceil75"]["equity_history"]) == 2
    assert persisted["arms"]["floor40_ceil75"]["holdings"]["SPY"]["entry_date"] == "2025-03-03"
