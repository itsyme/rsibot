"""Tests for Wilder's RSI and SMA calculations."""

import numpy as np
import pandas as pd
import pytest

from bot.indicators import compute_rsi, compute_sma


def test_rsi_monotonically_rising_is_100():
    prices = pd.Series(np.linspace(100.0, 200.0, 40))
    rsi = compute_rsi(prices, period=14)
    assert pd.isna(rsi.iloc[:14]).all()
    assert rsi.iloc[-1] == pytest.approx(100.0)


def test_rsi_monotonically_falling_is_0():
    prices = pd.Series(np.linspace(200.0, 100.0, 40))
    rsi = compute_rsi(prices, period=14)
    assert rsi.iloc[-1] == pytest.approx(0.0)


def test_rsi_flat_series_is_50():
    prices = pd.Series([100.0] * 30)
    rsi = compute_rsi(prices, period=14)
    assert rsi.iloc[-1] == pytest.approx(50.0)


def test_rsi_stays_bounded():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.02, 200)
    prices = pd.Series(100.0 * np.cumprod(1.0 + returns))
    rsi = compute_rsi(prices, period=14).dropna()
    assert (rsi >= 0.0).all() and (rsi <= 100.0).all()


def test_sma_basic():
    prices = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    sma = compute_sma(prices, period=3)
    assert pd.isna(sma.iloc[0]) and pd.isna(sma.iloc[1])
    assert sma.iloc[2] == pytest.approx(20.0)
    assert sma.iloc[4] == pytest.approx(40.0)
