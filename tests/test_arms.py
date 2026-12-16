"""Tests for the 4 active arms and single-JSON persistence."""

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


def test_config_loads_four_top_arms():
    cfg = load_config("config.yaml")
    assert len(cfg.arms) == 4
    assert all(not a.pause_during_earnings for a in cfg.arms)
    assert [(a.rsi_oversold, a.rsi_overbought) for a in cfg.arms] == [
        (40.0, 75.0),
        (45.0, 75.0),
        (40.0, 70.0),
        (45.0, 70.0),
    ]


def test_four_arms_persist_in_single_json(tmp_path):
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
    assert len(day1) == 4
    assert all(s.open_positions == 1 for s in day1)
    assert dash_html.exists()
    html_text = dash_html.read_text(encoding="utf-8")
    assert "__ARMS_DATA__" not in html_text
    assert "Floor 40 / Ceil 75" in html_text

    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert persisted["last_run_date"] == "2025-03-03"
    assert len(persisted["arms"]) == 4
    assert persisted["arms"]["floor40_ceil75"]["holdings"]["SPY"]["entry_date"] == "2025-03-03"
