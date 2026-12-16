"""Tests for dashboard payload generation and HTML rendering."""

import json

import numpy as np
import pandas as pd

from bot.config import BotConfig, RiskConfig, StrategyConfig
from bot.dashboard import build_dashboard_payload, render_dashboard_html


def _synthetic_bars(seed: int = 1, n_days: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    t = np.arange(n_days, dtype=float)
    close = 100.0 + 0.3 * t + 12.0 * np.sin(2.0 * np.pi * t / 28.0) + rng.normal(0, 0.5, n_days)
    return pd.DataFrame(
        {
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 500_000,
        },
        index=idx,
    )


def test_build_dashboard_payload_and_render_html():
    bars = {"SPY": _synthetic_bars(1), "AAPL": _synthetic_bars(2)}
    cfg = BotConfig(
        symbols=["SPY", "AAPL"],
        strategy=StrategyConfig(
            mode="momentum_pullback",
            rsi_period=10,
            rsi_oversold=35.0,
            rsi_overbought=65.0,
            trend_sma_period=50,
        ),
        risk=RiskConfig(position_size_pct=0.4, max_open_positions=2),
    )

    payload = build_dashboard_payload(cfg, bars, initial_capital=50_000.0)
    assert set(payload["strategies"].keys()) == {"momentum", "momentum_pullback", "mean_reversion"}
    assert len(payload["watchlist"]) == 2
    assert payload["benchmark"]["symbol"] == "SPY"

    html = render_dashboard_html(payload)
    assert "__DASHBOARD_DATA__" not in html
    assert "tailwindcss.min.js" in html
    assert '"benchmark"' in html
    # Ensure payload is valid JSON
    assert json.loads(json.dumps(payload))["initial_capital"] == 50_000.0
