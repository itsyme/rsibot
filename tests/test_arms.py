"""Tests for the 5-arm aggressiveness runner and unified multi-arm comparison dashboard."""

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


def test_config_loads_five_aggressiveness_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 5
    names = [a.name for a in cfg.arms]
    assert names == ["conservative", "moderate", "balanced", "growth", "aggressive"]
    # Oversold thresholds increase monotonically with aggressiveness
    oversolds = [a.rsi_oversold for a in cfg.arms]
    assert oversolds == sorted(oversolds)


def test_five_arms_diverge_by_aggressiveness_and_persist(tmp_path):
    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5),
    )

    # Mild dip after oscillating baseline -> RSI(5) lands between 30 and 45 (aggressive buys; conservative stays cash)
    base = [100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.0, 101.0, 100.3, 99.7, 98.5]
    mild_dip = {"SPY": _bars(base)}
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    day1 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=100_000.0,
        trading_date_override="2025-03-03",
        bars_override=mild_dip,
        clock_override=_open_clock(),
    )
    assert len(day1) == 5
    by_name = {s.arm.name: s for s in day1}

    # More aggressive arms should have opened a position while conservative did not
    assert by_name["aggressive"].open_positions == 1
    assert by_name["conservative"].open_positions == 0
    assert store_file.exists()
    assert dash_html.exists()
    html_text = dash_html.read_text(encoding="utf-8")
    assert "__ARMS_DATA__" not in html_text
    assert "Conservative (25 / 75)" in html_text
    assert "Aggressive (45 / 60)" in html_text

    # Day 2: Re-running reads the single JSON file, persists Day 1 holdings, and appends Day 2
    day2_bars = {"SPY": _bars(base + [100.5])}
    day2 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=100_000.0,
        trading_date_override="2025-03-04",
        bars_override=day2_bars,
        clock_override=_open_clock(),
    )
    by_name_d2 = {s.arm.name: s for s in day2}
    assert by_name_d2["aggressive"].open_positions == 1
    assert by_name_d2["aggressive"].equity > 100_000.0  # Rebound profit persisted from Day 1
    assert by_name_d2["conservative"].equity == 100_000.0  # Still all cash

    import json
    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert persisted["last_run_date"] == "2025-03-04"
    assert len(persisted["arms"]["aggressive"]["equity_history"]) == 2
    assert "SPY" in persisted["arms"]["aggressive"]["holdings"]
    assert persisted["arms"]["aggressive"]["holdings"]["SPY"]["entry_date"] == "2025-03-03"
