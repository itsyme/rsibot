"""Compare Daily (1d) vs Hourly (1h) RSI on the live Floor 52 strategy over ~600 calendar days.

Yahoo Finance caps free 1h bars at 730 calendar days, so we fetch ~720 days of 1h bars
(giving ~500+ hourly bars for indicator warm-up) and evaluate both Daily and Hourly arms
over the exact same 600-day window, with Sharpe computed on daily resampled equity so
the two timeframes are 100% apples-to-apples.
"""

from __future__ import annotations

import math
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yfinance as yf

from bot.backtest import (
    BacktestResult,
    buy_and_hold_benchmark,
    compare_arms,
    fetch_yfinance_bars,
)
from bot.config import load_config
from main import print_backtest_table


def fetch_hourly_bars(symbols: list[str], period: str = "720d") -> dict[str, pd.DataFrame]:
    raw = yf.download(
        tickers=symbols,
        period=period,
        interval="1h",
        auto_adjust=True,
        group_by="ticker",
        threads=False,
        progress=False,
    )
    if raw.empty:
        return {}
    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        if sym not in raw.columns.get_level_values(0):
            continue
        df = raw[sym].dropna(how="all").copy()
        if df.empty:
            continue
        df.columns = [str(c).lower() for c in df.columns]
        if df.index.tz is not None:
            df.index = df.index.tz_convert("America/New_York").tz_localize(None)
        result[sym] = df
    return result


def normalize_daily_sharpe(res: BacktestResult) -> BacktestResult:
    """Recompute Sharpe on daily end-of-day equity so hourly and daily Sharpe are comparable."""
    daily_eq = res.equity_curve.resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) > 1 and daily_ret.std() > 0:
        res.sharpe_ratio = float((daily_ret.mean() / daily_ret.std()) * math.sqrt(252))
    else:
        res.sharpe_ratio = 0.0
    return res


def main() -> None:
    cfg = load_config("config.yaml")
    fetch_symbols = list(cfg.symbols)
    for arm in cfg.arms:
        if arm.idle_cash_mode != "none" and arm.idle_cash_etf not in fetch_symbols:
            fetch_symbols.append(arm.idle_cash_etf)

    eval_start = (date.today() - timedelta(days=600)).isoformat()
    daily_fetch_start = (date.today() - timedelta(days=1000)).isoformat()

    print(f"Evaluating Daily (1d) vs Hourly (1h) from {eval_start} -> today across {', '.join(fetch_symbols)}...")
    daily_bars = fetch_yfinance_bars(fetch_symbols, start=daily_fetch_start)
    hourly_bars = fetch_hourly_bars(fetch_symbols, period="720d")

    print("\n=== 0 BPS SLIPPAGE (Daily vs. Hourly RSI, ~600 calendar days) ===")
    daily_res = compare_arms(cfg, daily_bars, initial_capital=10_000.0, eval_start=eval_start, commission_bps=0.0)
    for r in daily_res:
        r.strategy_mode = f"Daily  | {r.strategy_mode.replace('Floor 52 — ', '')}"

    hourly_res = compare_arms(cfg, hourly_bars, initial_capital=10_000.0, eval_start=eval_start, commission_bps=0.0)
    for r in hourly_res:
        normalize_daily_sharpe(r)
        r.strategy_mode = f"Hourly | {r.strategy_mode.replace('Floor 52 — ', '')}"

    bench = buy_and_hold_benchmark(daily_bars, symbol="SPY", initial_capital=10_000.0, eval_start=eval_start)
    rows = daily_res + hourly_res + ([bench] if bench else [])
    print_backtest_table(rows)

    print("\n=== 5 BPS SLIPPAGE / TRADE (Realistic Friction) ===")
    daily_res_5 = compare_arms(cfg, daily_bars, initial_capital=10_000.0, eval_start=eval_start, commission_bps=5.0)
    for r in daily_res_5:
        r.strategy_mode = f"Daily  | {r.strategy_mode.replace('Floor 52 — ', '')}"

    hourly_res_5 = compare_arms(cfg, hourly_bars, initial_capital=10_000.0, eval_start=eval_start, commission_bps=5.0)
    for r in hourly_res_5:
        normalize_daily_sharpe(r)
        r.strategy_mode = f"Hourly | {r.strategy_mode.replace('Floor 52 — ', '')}"

    rows_5 = daily_res_5 + hourly_res_5 + ([bench] if bench else [])
    print_backtest_table(rows_5)


if __name__ == "__main__":
    main()
