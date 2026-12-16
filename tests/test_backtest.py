"""Tests for portfolio backtester and DailyBotRunner with a mock broker."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from bot.backtest import compare_strategies, run_backtest
from bot.broker import AccountInfo, MarketClock, PositionInfo
from bot.config import BotConfig, LoggingConfig, RiskConfig, StrategyConfig
from bot.runner import DailyBotRunner


def _synthetic_oscillating_bars(n_days: int = 260) -> pd.DataFrame:
    """Create a realistic uptrending oscillating price series that generates RSI swings."""
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    t = np.arange(n_days, dtype=float)
    # Long-term uptrend + periodic swings to trigger RSI highs and lows
    close = 100.0 + 0.35 * t + 14.0 * np.sin(2.0 * np.pi * t / 30.0)
    return pd.DataFrame(
        {
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000,
        },
        index=idx,
    )


def test_backtest_runs_all_three_modes():
    bars = {"SYN": _synthetic_oscillating_bars(260)}
    cfg = BotConfig(
        symbols=["SYN"],
        strategy=StrategyConfig(
            mode="momentum_pullback",
            rsi_period=10,
            rsi_oversold=35.0,
            rsi_overbought=65.0,
            trend_sma_period=50,
        ),
        risk=RiskConfig(position_size_pct=0.5, max_open_positions=2, stop_loss_pct=0.10, trailing_stop_pct=0.12),
    )

    results = compare_strategies(cfg, bars, initial_capital=50_000.0)
    assert len(results) == 3
    for res in results:
        assert res.final_equity > 0
        assert res.total_trades >= 1
        assert len(res.equity_curve) == 260


class MockBroker:
    def __init__(self, bars: dict[str, pd.DataFrame]) -> None:
        self._bars = bars
        self.submitted_orders: list[tuple[str, str, float]] = []

    def get_account(self) -> AccountInfo:
        return AccountInfo(equity=100_000.0, cash=100_000.0, buying_power=100_000.0, paper=True)

    def get_positions(self) -> dict[str, PositionInfo]:
        return {}

    def get_clock(self) -> MarketClock:
        now = datetime.now(timezone.utc)
        return MarketClock(timestamp=now, is_open=True, next_open=now, next_close=now + timedelta(minutes=10))

    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]:
        return {s: self._bars[s] for s in symbols if s in self._bars}

    def submit_market_buy(self, symbol: str, qty: float) -> str:
        self.submitted_orders.append(("BUY", symbol, qty))
        return "MOCK-BUY-1"

    def submit_market_sell(self, symbol: str, qty: float) -> str:
        self.submitted_orders.append(("SELL", symbol, qty))
        return "MOCK-SELL-1"


def test_runner_executes_buy_and_respects_dry_run(tmp_path):
    # Sharp drop -> triggers mean_reversion BUY
    idx = pd.date_range("2024-01-01", periods=20, freq="B")
    closes = [100.0] * 14 + [95.0, 90.0, 85.0, 80.0, 75.0, 70.0]
    bars = {"AAPL": pd.DataFrame({"close": closes}, index=idx)}

    cfg = BotConfig(
        symbols=["AAPL"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, rsi_oversold=30.0, rsi_overbought=70.0),
        risk=RiskConfig(position_size_pct=0.10, max_open_positions=5),
        logging=LoggingConfig(trade_log_csv=str(tmp_path / "trades.csv")),
    )

    broker = MockBroker(bars)
    runner = DailyBotRunner(
        cfg,
        broker,
        state_path=tmp_path / "state.json",
        equity_csv_path=tmp_path / "equity_history.csv",
        live_dashboard_path=None,
    )

    dry_actions = runner.run_once(dry_run=True)
    assert len(dry_actions) == 1
    assert dry_actions[0].side == "BUY"
    assert broker.submitted_orders == []  # No live order on dry-run

    real_actions = runner.run_once(dry_run=False)
    assert len(real_actions) == 1
    assert len(broker.submitted_orders) == 1
    assert broker.submitted_orders[0][0] == "BUY"
    assert (tmp_path / "trades.csv").exists()
