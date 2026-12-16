"""Technical indicators computed on daily OHLCV bars."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI).

    Uses Wilder's exponential smoothing (alpha = 1 / period), matching TradingView
    and standard technical analysis libraries.

    Args:
        close: Series of daily closing prices.
        period: Lookback period (standard default is 14).

    Returns:
        Series of RSI values in [0, 100], with NaN during the warm-up window.
    """
    if period < 2:
        raise ValueError("RSI period must be >= 2.")

    close = close.astype(float)
    delta = close.diff()

    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    # Wilder's smoothing: EWM with alpha = 1 / period, min_periods = period
    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handle pure-up (avg_loss == 0, avg_gain > 0 -> 100) and flat (both == 0 -> 50)
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    rsi.iloc[:period] = np.nan
    rsi.name = f"rsi_{period}"
    return rsi


def compute_sma(close: pd.Series, period: int = 200) -> pd.Series:
    """Compute Simple Moving Average (SMA)."""
    if period < 1:
        raise ValueError("SMA period must be >= 1.")
    sma = close.astype(float).rolling(window=period, min_periods=period).mean()
    sma.name = f"sma_{period}"
    return sma


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average True Range (ATR) on daily OHLCV bars."""
    if period < 1:
        raise ValueError("ATR period must be >= 1.")
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    if "high" in df.columns and "low" in df.columns:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        tr = pd.concat(
            [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
    else:
        tr = close.diff().abs()
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    atr.name = f"atr_{period}"
    return atr


def add_indicators(
    df: pd.DataFrame,
    rsi_period: int = 14,
    trend_sma_period: int = 200,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Return a copy of an OHLCV DataFrame enriched with `rsi`, `trend_sma`, and `atr`."""
    if "close" not in df.columns:
        raise ValueError("DataFrame must contain a 'close' column.")

    out = df.copy()
    out["rsi"] = compute_rsi(out["close"], period=rsi_period)
    out["trend_sma"] = compute_sma(out["close"], period=trend_sma_period)
    out["atr"] = compute_atr(out, period=atr_period)
    return out
