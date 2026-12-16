"""Tests for all 3 DailyRSIStrategy modes."""

import numpy as np
import pandas as pd

from bot.config import StrategyConfig
from bot.strategy import DailyRSIStrategy, SignalAction


def _bars_from_closes(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_mean_reversion_buys_oversold_and_sells_overbought():
    cfg = StrategyConfig(mode="mean_reversion", rsi_period=5, rsi_oversold=30.0, rsi_overbought=70.0)
    strat = DailyRSIStrategy(cfg)

    # Sharp drop -> low RSI -> BUY
    falling = _bars_from_closes([100.0] * 10 + [95.0, 90.0, 85.0, 80.0, 75.0, 70.0])
    sig_buy = strat.evaluate("TEST", falling, has_open_position=False)
    assert sig_buy.action == SignalAction.BUY
    assert sig_buy.rsi <= 30.0

    # Sharp rally -> high RSI -> SELL when holding
    rising = _bars_from_closes([100.0] * 10 + [105.0, 110.0, 115.0, 120.0, 125.0, 130.0])
    sig_sell = strat.evaluate("TEST", rising, has_open_position=True)
    assert sig_sell.action == SignalAction.SELL
    assert sig_sell.rsi >= 70.0


def test_momentum_pullback_requires_uptrend():
    cfg = StrategyConfig(
        mode="momentum_pullback",
        rsi_period=5,
        rsi_oversold=35.0,
        rsi_overbought=70.0,
        use_trend_filter=True,
        trend_sma_period=20,
    )
    strat = DailyRSIStrategy(cfg)

    # Strong uptrend followed by a short dip that stays ABOVE the 20-day SMA
    uptrend_then_dip = list(np.linspace(100.0, 160.0, 25)) + [156.0, 152.0, 148.0, 145.0]
    sig = strat.evaluate("TEST", _bars_from_closes(uptrend_then_dip), has_open_position=False)
    assert sig.action == SignalAction.BUY
    assert sig.trend_sma is not None and sig.price > sig.trend_sma

    # Downtrend with oversold RSI -> should HOLD (trend filter blocks falling knife)
    downtrend = list(np.linspace(160.0, 100.0, 30))
    sig_blocked = strat.evaluate("TEST", _bars_from_closes(downtrend), has_open_position=False)
    assert sig_blocked.action == SignalAction.HOLD


def test_momentum_mode_buys_breakout_and_exits_weakness():
    cfg = StrategyConfig(
        mode="momentum",
        rsi_period=5,
        rsi_momentum_entry=55.0,
        rsi_momentum_exit=45.0,
        use_trend_filter=True,
        trend_sma_period=10,
    )
    strat = DailyRSIStrategy(cfg)

    # Flat/mild dip then single up day that pushes RSI across 55 while above 10-SMA
    closes = [100.0] * 12 + [102.0, 101.0, 100.5, 100.2, 100.1, 104.0]
    sig = strat.evaluate("TEST", _bars_from_closes(closes), has_open_position=False)
    assert sig.action == SignalAction.BUY
    assert sig.rsi > 55.0

    # Drop pushing RSI below 45 -> SELL when holding
    drop = [100.0] * 12 + [102.0, 101.0, 99.0, 96.0, 93.0, 90.0]
    sig_exit = strat.evaluate("TEST", _bars_from_closes(drop), has_open_position=True)
    assert sig_exit.action == SignalAction.SELL
    assert sig_exit.rsi <= 45.0
