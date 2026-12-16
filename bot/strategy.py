"""Daily RSI strategy signal generator supporting 3 modes:

1. `momentum_pullback` (default):
   - Combines long-term momentum with "buy low, sell high" RSI entries.
   - BUY when price > trend SMA (uptrend) AND daily RSI <= rsi_oversold (dip).
   - SELL when daily RSI >= rsi_overbought (rebound) OR price closes below trend SMA.

2. `momentum`:
   - Classic momentum breakout strategy.
   - BUY when daily RSI crosses ABOVE rsi_momentum_entry (e.g. 55) while in an uptrend (if enabled).
   - SELL when daily RSI drops BELOW rsi_momentum_exit (e.g. 45).

3. `mean_reversion`:
   - Pure oversold/overbought RSI strategy (no trend filter required).
   - BUY when daily RSI <= rsi_oversold (e.g. 30).
   - SELL when daily RSI >= rsi_overbought (e.g. 70).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from bot.config import StrategyConfig
from bot.indicators import add_indicators


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class TradeSignal:
    symbol: str
    action: SignalAction
    price: float
    rsi: float
    trend_sma: float | None
    reason: str
    # Score used to prioritize buy candidates when max_open_positions limits entries
    priority_score: float = 0.0


class DailyRSIStrategy:
    """Evaluates daily OHLCV bars and emits BUY / SELL / HOLD signals."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def evaluate(
        self,
        symbol: str,
        bars: pd.DataFrame,
        has_open_position: bool = False,
    ) -> TradeSignal:
        """Evaluate the latest daily bar for a symbol.

        Args:
            symbol: Ticker symbol.
            bars: Daily OHLCV DataFrame sorted ascending by date with a 'close' column.
            has_open_position: Whether the portfolio currently holds this symbol.
        """
        if bars.empty or len(bars) < self.config.rsi_period + 2:
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.HOLD,
                price=float(bars["close"].iloc[-1]) if not bars.empty else 0.0,
                rsi=float("nan"),
                trend_sma=None,
                reason="Insufficient historical bars for RSI calculation",
            )

        df = add_indicators(
            bars,
            rsi_period=self.config.rsi_period,
            trend_sma_period=self.config.trend_sma_period,
        )
        latest = df.iloc[-1]
        prev = df.iloc[-2]

        price = float(latest["close"])
        rsi = float(latest["rsi"])
        prev_rsi = float(prev["rsi"])
        trend_sma = None if pd.isna(latest["trend_sma"]) else float(latest["trend_sma"])

        if pd.isna(rsi):
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.HOLD,
                price=price,
                rsi=float("nan"),
                trend_sma=trend_sma,
                reason="RSI not yet warmed up",
            )

        mode = self.config.mode

        if mode == "momentum_pullback":
            return self._eval_momentum_pullback(symbol, price, rsi, trend_sma, has_open_position)
        if mode == "momentum":
            return self._eval_momentum(symbol, price, rsi, prev_rsi, trend_sma, has_open_position)
        if mode == "mean_reversion":
            return self._eval_mean_reversion(symbol, price, rsi, trend_sma, has_open_position)

        raise ValueError(f"Unsupported strategy mode: {mode}")

    def _in_uptrend(self, price: float, trend_sma: float | None) -> bool:
        if not self.config.use_trend_filter:
            return True
        if trend_sma is None:
            return False
        return price > trend_sma

    def _eval_momentum_pullback(
        self,
        symbol: str,
        price: float,
        rsi: float,
        trend_sma: float | None,
        has_open_position: bool,
    ) -> TradeSignal:
        uptrend = self._in_uptrend(price, trend_sma)

        if has_open_position:
            if rsi >= self.config.rsi_overbought:
                return TradeSignal(
                    symbol=symbol,
                    action=SignalAction.SELL,
                    price=price,
                    rsi=rsi,
                    trend_sma=trend_sma,
                    reason=f"RSI {rsi:.1f} >= overbought {self.config.rsi_overbought:.1f}",
                )
            if self.config.use_trend_filter and trend_sma is not None and price < trend_sma:
                return TradeSignal(
                    symbol=symbol,
                    action=SignalAction.SELL,
                    price=price,
                    rsi=rsi,
                    trend_sma=trend_sma,
                    reason=f"Price {price:.2f} broke below {self.config.trend_sma_period}-SMA ({trend_sma:.2f})",
                )
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.HOLD,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Holding position (RSI {rsi:.1f})",
            )

        if uptrend and rsi <= self.config.rsi_oversold:
            # Lower RSI = deeper pullback in an uptrend = higher priority
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.BUY,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Uptrend pullback: RSI {rsi:.1f} <= {self.config.rsi_oversold:.1f} above {self.config.trend_sma_period}-SMA",
                priority_score=100.0 - rsi,
            )

        return TradeSignal(
            symbol=symbol,
            action=SignalAction.HOLD,
            price=price,
            rsi=rsi,
            trend_sma=trend_sma,
            reason=f"No entry (RSI {rsi:.1f}, uptrend={uptrend})",
        )

    def _eval_momentum(
        self,
        symbol: str,
        price: float,
        rsi: float,
        prev_rsi: float,
        trend_sma: float | None,
        has_open_position: bool,
    ) -> TradeSignal:
        uptrend = self._in_uptrend(price, trend_sma)

        if has_open_position:
            if rsi <= self.config.rsi_momentum_exit:
                return TradeSignal(
                    symbol=symbol,
                    action=SignalAction.SELL,
                    price=price,
                    rsi=rsi,
                    trend_sma=trend_sma,
                    reason=f"Momentum faded: RSI {rsi:.1f} <= {self.config.rsi_momentum_exit:.1f}",
                )
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.HOLD,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Riding momentum (RSI {rsi:.1f})",
            )

        crossed_above = (not pd.isna(prev_rsi)) and prev_rsi <= self.config.rsi_momentum_entry < rsi
        if uptrend and crossed_above:
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.BUY,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Momentum breakout: RSI crossed above {self.config.rsi_momentum_entry:.1f} ({prev_rsi:.1f} -> {rsi:.1f})",
                priority_score=rsi,
            )

        return TradeSignal(
            symbol=symbol,
            action=SignalAction.HOLD,
            price=price,
            rsi=rsi,
            trend_sma=trend_sma,
            reason=f"No breakout (RSI {rsi:.1f}, uptrend={uptrend})",
        )

    def _eval_mean_reversion(
        self,
        symbol: str,
        price: float,
        rsi: float,
        trend_sma: float | None,
        has_open_position: bool,
    ) -> TradeSignal:
        if has_open_position:
            if rsi >= self.config.rsi_overbought:
                return TradeSignal(
                    symbol=symbol,
                    action=SignalAction.SELL,
                    price=price,
                    rsi=rsi,
                    trend_sma=trend_sma,
                    reason=f"RSI {rsi:.1f} >= overbought {self.config.rsi_overbought:.1f}",
                )
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.HOLD,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Holding mean-reversion position (RSI {rsi:.1f})",
            )

        if rsi <= self.config.rsi_oversold:
            return TradeSignal(
                symbol=symbol,
                action=SignalAction.BUY,
                price=price,
                rsi=rsi,
                trend_sma=trend_sma,
                reason=f"Oversold: RSI {rsi:.1f} <= {self.config.rsi_oversold:.1f}",
                priority_score=100.0 - rsi,
            )

        return TradeSignal(
            symbol=symbol,
            action=SignalAction.HOLD,
            price=price,
            rsi=rsi,
            trend_sma=trend_sma,
            reason=f"Neutral RSI {rsi:.1f}",
        )
