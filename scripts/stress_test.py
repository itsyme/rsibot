"""Overfitting & regime stress test for the live RSI bot configuration.

Evaluates the live arms + SPY Buy & Hold across:
  1. First 5 Years (2016-12-18 -> 2021-12-17)
  2. 2022 Bear Market (2022-01-01 -> 2022-12-31)
  3. Last 5 Years (2021-12-18 -> today)
  4. Full 10 Years with 0 bps, 5 bps, and 10 bps slippage/commission per trade
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from bot.backtest import buy_and_hold_benchmark, compare_arms, fetch_yfinance_bars
from bot.config import load_config
from main import print_backtest_table


def _slice_bars(bars: dict[str, pd.DataFrame], end: str | None) -> dict[str, pd.DataFrame]:
    if end is None:
        return bars
    end_ts = pd.Timestamp(end)
    return {sym: df[df.index <= end_ts] for sym, df in bars.items()}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Overfitting & regime stress test")
    parser.add_argument("--config", default="config.yaml", help="Config YAML path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    fetch_symbols = list(cfg.symbols)
    for arm in cfg.arms:
        if arm.idle_cash_mode != "none" and arm.idle_cash_etf not in fetch_symbols:
            fetch_symbols.append(arm.idle_cash_etf)
    if "SPY" not in fetch_symbols:
        fetch_symbols.append("SPY")

    print(f"Downloading 11+ years of daily bars for {', '.join(fetch_symbols)}...")
    bars = fetch_yfinance_bars(fetch_symbols, start="2015-11-01")

    windows = [
        ("REGIME 1: First 5 Years (2016-12-18 -> 2021-12-17, 0 bps)", "2016-12-18", "2021-12-17", 0.0),
        ("REGIME 2: 2022 Bear Market (2022-01-01 -> 2022-12-31, 0 bps)", "2022-01-01", "2022-12-31", 0.0),
        ("REGIME 3: Last 5 Years (2021-12-18 -> today, 0 bps)", "2021-12-18", None, 0.0),
        ("FRICTION 1: Full 10 Years with 5 bps slippage/trade", "2016-12-18", None, 5.0),
        ("FRICTION 2: Full 10 Years with 10 bps slippage/trade", "2016-12-18", None, 10.0),
    ]

    for title, start, end, bps in windows:
        print(f"\n=== {title} ===")
        sub_bars = _slice_bars(bars, end)
        results = compare_arms(cfg, sub_bars, initial_capital=10_000.0, eval_start=start, commission_bps=bps)
        bench = buy_and_hold_benchmark(sub_bars, symbol="SPY", initial_capital=10_000.0, eval_start=start)
        if bench is not None:
            results.append(bench)
        print_backtest_table(results)


if __name__ == "__main__":
    main()
