"""Historical daily portfolio backtester for DailyRSIStrategy."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from bot.config import BotConfig, VALID_STRATEGY_MODES
from bot.earnings import is_in_earnings_season
from bot.indicators import add_indicators
from bot.risk import RiskManager
from bot.strategy import DailyRSIStrategy, SignalAction, evaluate_ceiling_exit

logger = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    symbol: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    qty: float
    entry_price: float
    exit_price: float
    pnl: float
    return_pct: float
    exit_reason: str


@dataclass
class BacktestResult:
    strategy_mode: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    total_trades: int
    win_rate_pct: float
    avg_trade_return_pct: float
    trades: list[BacktestTrade]
    equity_curve: pd.Series
    avg_cash_pct: float = 0.0


def fetch_yfinance_bars(symbols: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV bars from Yahoo Finance in a single batched request."""
    import yfinance as yf

    if not symbols:
        return {}

    raw = yf.download(
        tickers=symbols,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=False,
        progress=False,
    )
    if raw.empty:
        return {}

    result: dict[str, pd.DataFrame] = {}
    if len(symbols) == 1:
        sym = symbols[0]
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(-1)
        df.columns = [str(c).lower() for c in df.columns]
        cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[cols].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if not df.empty:
            result[sym] = df
        return result

    top_level = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    for sym in symbols:
        if sym not in top_level:
            logger.warning("No yfinance data returned for %s", sym)
            continue
        df = raw[sym].copy()
        df.columns = [str(c).lower() for c in df.columns]
        cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[cols].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        if not df.empty:
            result[sym] = df
    return result


def generate_demo_bars(
    symbols: list[str],
    start: str = "2021-01-01",
    end: str = "2025-12-31",
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate realistic correlated multi-year daily OHLCV bars for offline demos & testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    # Shared market factor with realistic bull/correction cycles
    t = np.linspace(0.0, 1.0, n)
    market_cycle = 0.00045 + 0.0005 * np.sin(2.0 * np.pi * t * 2.5)
    market_shocks = rng.normal(0.0, 0.0095, n)

    base_prices = {
        "SPY": 370.0,
        "QQQ": 310.0,
        "DIA": 305.0,
        "MDY": 420.0,
        "IWM": 195.0,
        "EFA": 72.0,
        "GLD": 175.0,
        "TLT": 145.0,
        "DBC": 16.0,
        "UUP": 25.0,
        "AAPL": 130.0,
        "MSFT": 220.0,
        "NVDA": 135.0,
        "AMZN": 160.0,
        "META": 270.0,
        "GOOGL": 90.0,
    }
    betas = {
        "SPY": 1.0,
        "QQQ": 1.22,
        "DIA": 0.90,
        "MDY": 1.12,
        "IWM": 1.25,
        "EFA": 0.85,
        "GLD": 0.15,
        "TLT": -0.25,
        "DBC": 0.30,
        "UUP": -0.35,
        "AAPL": 1.15,
        "MSFT": 1.1,
        "NVDA": 1.7,
        "AMZN": 1.3,
        "META": 1.4,
        "GOOGL": 1.2,
    }

    result: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        beta = betas.get(sym, 1.15)
        start_px = base_prices.get(sym, 100.0)
        idio_vol = 0.011 * beta
        # Add mild mean-reverting swings so daily RSI crosses oversold/overbought naturally
        swing = 0.0022 * np.sin(2.0 * np.pi * np.arange(n) / rng.uniform(22.0, 38.0) + rng.uniform(0, 6.28))
        daily_ret = market_cycle * beta + beta * market_shocks + rng.normal(0.0, idio_vol, n) + swing
        close = start_px * np.cumprod(1.0 + daily_ret)
        intraday_spread = np.abs(rng.normal(0.008, 0.004, n))
        df = pd.DataFrame(
            {
                "open": close * (1.0 + rng.normal(0.0, 0.003, n)),
                "high": close * (1.0 + intraday_spread),
                "low": close * (1.0 - intraday_spread),
                "close": close,
                "volume": rng.integers(8_000_000, 65_000_000, size=n),
            },
            index=dates,
        )
        result[sym] = df
    return result


def run_backtest(
    config: BotConfig,
    bars_by_symbol: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    commission_bps: float = 0.0,
    eval_start: str | None = None,
) -> BacktestResult:
    """Run a portfolio-level daily close-to-close backtest.

    Signals are evaluated on each trading day's close using only data available up to
    that close (no look-ahead bias). If `eval_start` is provided, earlier bars are used
    only to warm up indicators (e.g. 200-day SMA and RSI) before trading begins.
    """
    strategy = DailyRSIStrategy(config.strategy)
    risk = RiskManager(config.risk)

    # Pre-compute indicators once per symbol for speed
    enriched: dict[str, pd.DataFrame] = {}
    all_dates: set[pd.Timestamp] = set()
    for sym, df in bars_by_symbol.items():
        if df.empty:
            continue
        ind_df = add_indicators(
            df.sort_index(),
            rsi_period=config.strategy.rsi_period,
            trend_sma_period=config.strategy.trend_sma_period,
            atr_period=config.risk.atr_period,
        )
        enriched[sym] = ind_df
        all_dates.update(ind_df.index)

    if not all_dates:
        raise ValueError("No historical bar data available to backtest.")

    calendar = sorted(all_dates)
    if eval_start is not None:
        start_ts = pd.Timestamp(eval_start)
        filtered = [d for d in calendar if d >= start_ts]
        if filtered:
            calendar = filtered
    cash = float(initial_capital)
    # open_positions[sym] = {"qty": float, "entry_price": float, "entry_date": Timestamp, "peak_price": float}
    open_positions: dict[str, dict] = {}
    sweep_pos: dict | None = None  # {"symbol": str, "qty": float}
    trades: list[BacktestTrade] = []
    equity_records: list[tuple[pd.Timestamp, float]] = []
    cash_pcts: list[float] = []

    fee_rate = commission_bps / 10_000.0
    trade_symbols = [s for s in config.symbols if s in enriched]

    for dt in calendar:
        # 0. Mark-to-market & unwind idle-cash sweep into available cash for today's decisions
        if sweep_pos is not None:
            s_sym = sweep_pos["symbol"]
            s_df = enriched.get(s_sym)
            if s_df is not None and not s_df.loc[:dt].empty:
                s_price = float(s_df.loc[:dt, "close"].iloc[-1])
                cash += float(sweep_pos["qty"]) * s_price
            sweep_pos = None

        # 1. Mark-to-market & evaluate exits (unless paused for earnings season)
        buy_candidates: list[tuple[str, float, float, str]] = []  # (symbol, price, priority, reason)
        paused_today = config.strategy.pause_during_earnings and is_in_earnings_season(dt)

        for sym in trade_symbols:
            df = enriched[sym]
            if paused_today:
                break
            if dt not in df.index:
                continue
            loc = df.index.get_loc(dt)
            if isinstance(loc, slice):
                loc = loc.stop - 1
            if loc < 1:
                continue

            row = df.iloc[loc]
            prev_row = df.iloc[loc - 1]
            price = float(row["close"])
            rsi = float(row["rsi"])
            prev_rsi = float(prev_row["rsi"])
            trend_sma = None if pd.isna(row["trend_sma"]) else float(row["trend_sma"])

            if pd.isna(rsi):
                continue

            has_pos = sym in open_positions
            # Reuse the strategy's internal mode logic directly on precomputed values
            if config.strategy.mode == "momentum_pullback":
                sig = strategy._eval_momentum_pullback(sym, price, rsi, trend_sma, has_pos, prev_rsi=prev_rsi)
            elif config.strategy.mode == "momentum":
                sig = strategy._eval_momentum(sym, price, rsi, prev_rsi, trend_sma, has_pos)
            else:
                sig = strategy._eval_mean_reversion(sym, price, rsi, trend_sma, has_pos, prev_rsi=prev_rsi)

            if has_pos:
                pos = open_positions[sym]
                pos["peak_price"] = max(pos["peak_price"], price)
                ceil_exit, ceil_reason, trig, c_peak = evaluate_ceiling_exit(
                    config=config.strategy,
                    price=price,
                    rsi=rsi,
                    trend_sma=trend_sma,
                    ceiling_triggered=pos["ceiling_triggered"],
                    ceiling_peak=pos["ceiling_peak"],
                )
                pos["ceiling_triggered"] = trig
                pos["ceiling_peak"] = c_peak

                # Once a ceiling trailing stop is armed, let it govern trailing exits (avoids 8% risk trail overriding 9%/10%)
                use_generic_trail = not (config.strategy.ceiling_exit_mode == "trail_on_ceiling" and trig)
                risk_exit = risk.check_exit_rules(
                    entry_price=pos["entry_price"],
                    current_price=price,
                    highest_price_since_entry=pos["peak_price"] if use_generic_trail else None,
                    entry_atr=pos.get("entry_atr"),
                )

                if risk_exit.should_exit or ceil_exit:
                    exit_reason = risk_exit.reason if risk_exit.should_exit else ceil_reason
                    proceeds = pos["qty"] * price * (1.0 - fee_rate)
                    cost_basis = pos["qty"] * pos["entry_price"]
                    pnl = proceeds - cost_basis
                    ret_pct = (price / pos["entry_price"] - 1.0) * 100.0
                    cash += proceeds
                    trades.append(
                        BacktestTrade(
                            symbol=sym,
                            entry_date=pos["entry_date"],
                            exit_date=dt,
                            qty=pos["qty"],
                            entry_price=pos["entry_price"],
                            exit_price=price,
                            pnl=pnl,
                            return_pct=ret_pct,
                            exit_reason=exit_reason,
                        )
                    )
                    del open_positions[sym]
            elif sig.action == SignalAction.BUY:
                buy_candidates.append((sym, price, sig.priority_score, sig.reason))

        # 2. Compute current equity before opening new positions
        holdings_value = 0.0
        for sym, pos in open_positions.items():
            df = enriched[sym]
            last_price = float(df.loc[:dt, "close"].iloc[-1])
            holdings_value += pos["qty"] * last_price
        equity = cash + holdings_value

        # 3. Open new positions ranked by priority
        buy_candidates.sort(key=lambda item: item[2], reverse=True)
        for sym, price, _, _ in buy_candidates:
            if not risk.can_open_new_position(len(open_positions)):
                break
            qty = risk.calculate_order_quantity(equity=equity, available_cash=cash, price=price)
            if qty <= 0:
                continue
            cost = qty * price * (1.0 + fee_rate)
            if cost > cash:
                continue
            cash -= cost
            atr_val = enriched[sym].loc[dt, "atr"] if dt in enriched[sym].index else float("nan")
            if isinstance(atr_val, pd.Series):
                atr_val = atr_val.iloc[-1]
            entry_atr = None if pd.isna(atr_val) else float(atr_val)
            open_positions[sym] = {
                "qty": qty,
                "entry_price": price,
                "entry_date": dt,
                "peak_price": price,
                "entry_atr": entry_atr,
                "ceiling_triggered": False,
                "ceiling_peak": 0.0,
            }

        # 3b. Sweep any remaining idle cash into T-bills (BIL) or SPY>200-SMA
        idle_mode = config.strategy.idle_cash_mode
        if idle_mode != "none" and cash > 1e-6:
            target_sym: str | None = None
            if idle_mode == "tbill":
                target_sym = config.strategy.idle_cash_etf
            elif idle_mode == "spy_trend_tbill":
                spy_df = enriched.get("SPY")
                if spy_df is not None and dt in spy_df.index:
                    spy_row = spy_df.loc[dt]
                    if isinstance(spy_row, pd.DataFrame):
                        spy_row = spy_row.iloc[-1]
                    spy_close = float(spy_row["close"])
                    spy_sma = spy_row["trend_sma"]
                    if pd.notna(spy_sma) and spy_close > float(spy_sma):
                        target_sym = "SPY"
                if target_sym is None:
                    target_sym = config.strategy.idle_cash_etf
            if target_sym and target_sym in enriched and not enriched[target_sym].loc[:dt].empty:
                t_price = float(enriched[target_sym].loc[:dt, "close"].iloc[-1])
                if t_price > 0:
                    sweep_pos = {"symbol": target_sym, "qty": cash / t_price}
                    cash = 0.0

        # 4. Record end-of-day equity
        eod_holdings = 0.0
        for sym, pos in open_positions.items():
            df = enriched[sym]
            last_price = float(df.loc[:dt, "close"].iloc[-1])
            eod_holdings += pos["qty"] * last_price
        eod_sweep = 0.0
        if sweep_pos is not None:
            s_df = enriched[sweep_pos["symbol"]]
            eod_sweep = float(sweep_pos["qty"]) * float(s_df.loc[:dt, "close"].iloc[-1])
        eod_equity = cash + eod_holdings + eod_sweep
        equity_records.append((dt, eod_equity))
        cash_pcts.append((cash / eod_equity * 100.0) if eod_equity > 0 else 100.0)

    equity_curve = pd.Series(
        [val for _, val in equity_records],
        index=pd.DatetimeIndex([dt for dt, _ in equity_records]),
        name="equity",
    )

    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    days = max((equity_curve.index[-1] - equity_curve.index[0]).days, 1)
    years = days / 365.25
    cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0

    daily_returns = equity_curve.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe_ratio = float((daily_returns.mean() / daily_returns.std()) * math.sqrt(252))
    else:
        sharpe_ratio = 0.0

    running_max = equity_curve.cummax()
    drawdown = (equity_curve / running_max - 1.0) * 100.0
    max_drawdown_pct = float(drawdown.min())

    total_trades = len(trades)
    wins = sum(1 for t in trades if t.pnl > 0)
    win_rate_pct = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    avg_trade_return_pct = float(np.mean([t.return_pct for t in trades])) if total_trades > 0 else 0.0
    avg_cash_pct = float(np.mean(cash_pcts)) if cash_pcts else 0.0

    return BacktestResult(
        strategy_mode=config.strategy.mode,
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        cagr_pct=cagr_pct,
        sharpe_ratio=sharpe_ratio,
        max_drawdown_pct=max_drawdown_pct,
        total_trades=total_trades,
        win_rate_pct=win_rate_pct,
        avg_trade_return_pct=avg_trade_return_pct,
        trades=trades,
        equity_curve=equity_curve,
        avg_cash_pct=avg_cash_pct,
    )


def compare_strategies(
    config: BotConfig,
    bars_by_symbol: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    eval_start: str | None = None,
) -> list[BacktestResult]:
    """Run backtests across all three RSI strategy modes for side-by-side comparison."""
    results: list[BacktestResult] = []
    for mode in VALID_STRATEGY_MODES:
        mode_cfg = replace(config, strategy=replace(config.strategy, mode=mode))
        results.append(run_backtest(mode_cfg, bars_by_symbol, initial_capital=initial_capital, eval_start=eval_start))
    return results


def compare_arms(
    config: BotConfig,
    bars_by_symbol: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    eval_start: str | None = None,
    commission_bps: float = 0.0,
) -> list[BacktestResult]:
    """Run historical backtests across all configured aggressiveness arms."""
    results: list[BacktestResult] = []
    for arm in config.arms:
        arm_strat = replace(
            config.strategy,
            mode=arm.mode or config.strategy.mode,
            rsi_oversold=arm.rsi_oversold,
            rsi_overbought=arm.rsi_overbought,
            pause_during_earnings=arm.pause_during_earnings,
            ceiling_exit_mode=arm.ceiling_exit_mode,
            ceiling_stop_pct=arm.ceiling_stop_pct,
            ceiling_crossunder_rsi=arm.ceiling_crossunder_rsi,
            require_rsi_recovery=arm.require_rsi_recovery,
            idle_cash_mode=arm.idle_cash_mode,
            idle_cash_etf=arm.idle_cash_etf,
        )
        arm_risk = replace(
            config.risk,
            max_open_positions=arm.max_open_positions if arm.max_open_positions is not None else config.risk.max_open_positions,
            position_size_pct=arm.position_size_pct if arm.position_size_pct is not None else config.risk.position_size_pct,
            stop_loss_pct=arm.stop_loss_pct if arm.stop_loss_pct is not None else config.risk.stop_loss_pct,
            atr_stop_multiplier=(
                arm.atr_stop_multiplier if arm.atr_stop_multiplier is not None else config.risk.atr_stop_multiplier
            ),
        )
        arm_cfg = replace(config, strategy=arm_strat, risk=arm_risk)
        res = run_backtest(
            arm_cfg,
            bars_by_symbol,
            initial_capital=initial_capital,
            commission_bps=commission_bps,
            eval_start=eval_start,
        )
        res.strategy_mode = arm.label
        results.append(res)
    return results


def buy_and_hold_benchmark(
    bars_by_symbol: dict[str, pd.DataFrame],
    symbol: str = "SPY",
    initial_capital: float = 100_000.0,
    eval_start: str | None = None,
) -> BacktestResult | None:
    """Compute a buy-and-hold benchmark BacktestResult over the exact same evaluation window."""
    df = bars_by_symbol.get(symbol)
    if df is None or df.empty:
        return None
    df = df.sort_index()
    if eval_start is not None:
        filtered = df[df.index >= pd.Timestamp(eval_start)]
        if not filtered.empty:
            df = filtered
    closes = df["close"].astype(float)
    if len(closes) < 2:
        return None

    equity_curve = (closes / float(closes.iloc[0])) * float(initial_capital)
    equity_curve.name = "equity"
    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    days = max((equity_curve.index[-1] - equity_curve.index[0]).days, 1)
    years = days / 365.25
    cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 else 0.0

    daily_returns = equity_curve.pct_change().dropna()
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe_ratio = float((daily_returns.mean() / daily_returns.std()) * math.sqrt(252))
    else:
        sharpe_ratio = 0.0

    drawdown = (equity_curve / equity_curve.cummax() - 1.0) * 100.0
    max_drawdown_pct = float(drawdown.min())

    return BacktestResult(
        strategy_mode=f"{symbol} Buy & Hold",
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        cagr_pct=cagr_pct,
        sharpe_ratio=sharpe_ratio,
        max_drawdown_pct=max_drawdown_pct,
        total_trades=1,
        win_rate_pct=100.0 if total_return_pct > 0 else 0.0,
        avg_trade_return_pct=total_return_pct,
        trades=[],
        equity_curve=equity_curve,
    )

