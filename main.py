"""CLI entry point for the Daily RSI Trading Bot."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from bot.arms import run_all_arms
from bot.backtest import (
    BacktestResult,
    buy_and_hold_benchmark,
    compare_arms,
    compare_strategies,
    fetch_yfinance_bars,
    generate_demo_bars,
    run_backtest,
)
from bot.broker import AlpacaBroker
from bot.config import BotConfig, load_config
from bot.dashboard import build_dashboard_payload, export_arms_dashboard, export_live_dashboard, render_dashboard_html
from bot.paper_broker import LocalPaperBroker
from bot.runner import DailyBotRunner


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def apply_live_safeguard(config: BotConfig, live_flag: bool) -> None:
    """Require both config/env AND explicit --live CLI flag before trading real money."""
    if live_flag:
        config.mode = "live"
    elif config.mode == "live":
        logging.warning(
            "config.yaml specifies mode=live, but --live flag was not passed. "
            "Defaulting to PAPER mode for safety."
        )
        config.mode = "paper"


def print_backtest_table(results: list[BacktestResult]) -> None:
    header = (
        f"{'Strategy / Arm':<34} {'Final Equity':>14} {'Total Ret':>10} {'CAGR':>8} "
        f"{'Sharpe':>7} {'Max DD':>9} {'Trades':>7} {'Win Rate':>9} {'Avg Cash':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.strategy_mode:<34} "
            f"${r.final_equity:>13,.2f} "
            f"{r.total_return_pct:>9.2f}% "
            f"{r.cagr_pct:>7.2f}% "
            f"{r.sharpe_ratio:>7.2f} "
            f"{r.max_drawdown_pct:>8.2f}% "
            f"{r.total_trades:>7d} "
            f"{r.win_rate_pct:>8.1f}% "
            f"{r.avg_cash_pct:>8.1f}%"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily RSI Momentum & Mean-Reversion Trading Bot (Alpaca)")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file (default: config.yaml)")
    parser.add_argument("--live", action="store_true", help="Enable LIVE trading (default is paper trading)")
    parser.add_argument(
        "--broker",
        choices=["alpaca", "local"],
        default="alpaca",
        help="Broker backend: 'alpaca' (default, paper/live) or 'local' (persistent local paper ledger, no API key)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_once = subparsers.add_parser("once", help="Run one daily signal evaluation & order cycle immediately")
    p_once.add_argument("--dry-run", action="store_true", help="Evaluate signals without submitting orders")
    p_once.add_argument(
        "--only-if-open",
        action="store_true",
        help="Exit without trading if the US market is currently closed (recommended for cron)",
    )

    p_arms = subparsers.add_parser(
        "run-arms",
        help="Run one daily cycle across all 5 aggressiveness arms with isolated persistent portfolios",
    )
    p_arms.add_argument("--dry-run", action="store_true", help="Evaluate signals without executing orders or saving state")
    p_arms.add_argument(
        "--only-if-open",
        action="store_true",
        help="Exit without trading if the US market is currently closed (recommended for scheduled runs)",
    )
    p_arms.add_argument("--capital", type=float, default=10_000.0, help="Starting capital per arm (default: 10000)")
    p_arms.add_argument("--date", default=None, help="Optional trading date override (YYYY-MM-DD) for backfill")

    p_arms_rep = subparsers.add_parser(
        "arms-report",
        help="Regenerate reports/live_dashboard.html comparing all 5 aggressiveness arms",
    )
    p_arms_rep.add_argument(
        "--output",
        default="reports/live_dashboard.html",
        help="Output HTML file path (default: reports/live_dashboard.html)",
    )

    p_run = subparsers.add_parser("run", help="Run continuously, executing once daily before market close")
    p_run.add_argument("--dry-run", action="store_true", help="Evaluate signals without submitting orders")

    subparsers.add_parser("status", help="Show account summary and persistent open holdings")

    p_live = subparsers.add_parser(
        "live-report",
        help="Regenerate reports/live_dashboard.html from persistent daily equity & holdings logs",
    )
    p_live.add_argument(
        "--output",
        default="reports/live_dashboard.html",
        help="Output HTML file path (default: reports/live_dashboard.html)",
    )

    p_bt = subparsers.add_parser("backtest", help="Backtest strategy on historical daily bars via yfinance")
    p_bt.add_argument("--start", default="2021-01-01", help="Backtest start date YYYY-MM-DD (default: 2021-01-01)")
    p_bt.add_argument("--end", default=None, help="Backtest end date YYYY-MM-DD (default: today)")
    p_bt.add_argument("--capital", type=float, default=10_000.0, help="Starting capital (default: 10000)")
    p_bt.add_argument(
        "--mode",
        choices=["momentum_pullback", "momentum", "mean_reversion"],
        default=None,
        help="Override strategy mode from config.yaml",
    )
    p_bt.add_argument(
        "--compare",
        action="store_true",
        help="Compare momentum_pullback, momentum, and mean_reversion side-by-side",
    )
    p_bt.add_argument(
        "--compare-arms",
        action="store_true",
        help="Compare all 5 aggressiveness arms side-by-side",
    )
    p_bt.add_argument("--demo", action="store_true", help="Use offline simulated market data")

    p_dash = subparsers.add_parser("dashboard", help="Generate a standalone interactive HTML results dashboard")
    p_dash.add_argument("--start", default="2021-01-01", help="Backtest start date YYYY-MM-DD (default: 2021-01-01)")
    p_dash.add_argument("--end", default=None, help="Backtest end date YYYY-MM-DD (default: today)")
    p_dash.add_argument("--capital", type=float, default=10_000.0, help="Starting capital (default: 10000)")
    p_dash.add_argument(
        "--output",
        default="reports/dashboard.html",
        help="Output HTML file path (default: reports/dashboard.html)",
    )
    p_dash.add_argument("--demo", action="store_true", help="Use offline simulated market data")

    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config.logging.level)
    apply_live_safeguard(config, args.live)

    if args.command == "arms-report":
        out_path = export_arms_dashboard(config=config, output_path=args.output)
        print(f"5-arm live dashboard written to {out_path.resolve()}")
        return 0

    if args.command == "run-arms":
        summaries = run_all_arms(
            config=config,
            initial_cash=args.capital,
            dry_run=args.dry_run,
            only_if_market_open=args.only_if_open,
            use_alpaca_data=(args.broker == "alpaca"),
            trading_date_override=args.date,
        )
        if not summaries:
            print("Market closed; skipped all arms.")
            return 0
        print(f"\n{'Arm':<24} {'RSI Buy/Sell':<14} {'Equity':>12} {'Cash':>12} {'Open':>5} {'Orders':>7}")
        print("-" * 78)
        for s in summaries:
            print(
                f"{s.arm.label:<24} "
                f"{s.arm.rsi_oversold:>4.0f} / {s.arm.rsi_overbought:<7.0f} "
                f"${s.equity:>11,.2f} "
                f"${s.cash:>11,.2f} "
                f"{s.open_positions:>5d} "
                f"{len(s.actions):>7d}"
            )
        print()
        return 0

    if args.command == "live-report":
        out_path = export_live_dashboard(
            output_path=args.output,
            trades_csv_path=config.logging.trade_log_csv,
            strategy_mode=config.strategy.mode,
        )
        print(f"Live performance dashboard written to {out_path.resolve()}")
        return 0

    if args.command == "dashboard":
        if args.demo:
            bars = generate_demo_bars(config.symbols, start=args.start, end=args.end or "2025-12-31")
            source_label = "Simulated Sample Data"
        else:
            print(f"Downloading daily bars for {', '.join(config.symbols)} starting {args.start}...")
            bars = fetch_yfinance_bars(config.symbols, start=args.start, end=args.end)
            source_label = "Yahoo Finance Daily Bars"
        payload = build_dashboard_payload(config, bars, initial_capital=args.capital, data_source=source_label)
        html = render_dashboard_html(payload)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
        print(f"Dashboard written to {out_path.resolve()}")
        return 0

    if args.command == "backtest":
        from datetime import date, timedelta

        if args.mode:
            config.strategy.mode = args.mode
        warmup_days = max(config.strategy.trend_sma_period, config.strategy.rsi_period) * 2
        fetch_start = (date.fromisoformat(args.start) - timedelta(days=warmup_days)).isoformat()
        fetch_symbols = list(config.symbols)
        for arm in config.arms:
            if arm.idle_cash_mode != "none" and arm.idle_cash_etf not in fetch_symbols:
                fetch_symbols.append(arm.idle_cash_etf)
            if arm.idle_cash_mode == "spy_trend_tbill" and "SPY" not in fetch_symbols:
                fetch_symbols.append("SPY")
        if config.strategy.idle_cash_mode != "none" and config.strategy.idle_cash_etf not in fetch_symbols:
            fetch_symbols.append(config.strategy.idle_cash_etf)
        if "SPY" not in fetch_symbols:
            fetch_symbols.append("SPY")

        if args.demo:
            bars = generate_demo_bars(fetch_symbols, start=fetch_start, end=args.end or "2025-12-31")
        else:
            print(
                f"Downloading daily bars for {', '.join(fetch_symbols)} "
                f"(warm-up from {fetch_start}, evaluating from {args.start})..."
            )
            bars = fetch_yfinance_bars(fetch_symbols, start=fetch_start, end=args.end)
        if args.compare_arms:
            results = compare_arms(config, bars, initial_capital=args.capital, eval_start=args.start)
        elif args.compare:
            results = compare_strategies(config, bars, initial_capital=args.capital, eval_start=args.start)
        else:
            results = [run_backtest(config, bars, initial_capital=args.capital, eval_start=args.start)]
        bench = buy_and_hold_benchmark(bars, symbol="SPY", initial_capital=args.capital, eval_start=args.start)
        if bench is not None:
            results.append(bench)
        print_backtest_table(results)
        return 0

    broker = LocalPaperBroker() if args.broker == "local" else AlpacaBroker(config)

    if args.command == "status":
        acct = broker.get_account()
        positions = broker.get_positions()
        clock = broker.get_clock()
        print(f"\nBroker:       {args.broker.upper()} ({'PAPER' if acct.paper else 'LIVE'})")
        print(f"Market Open:  {clock.is_open} (next close: {clock.next_close})")
        print(f"Equity:       ${acct.equity:,.2f}")
        print(f"Cash:         ${acct.cash:,.2f}")
        print(f"Buying Power: ${acct.buying_power:,.2f}")
        print(f"Positions ({len(positions)}):")
        for sym, pos in sorted(positions.items()):
            print(
                f"  {sym:<6} qty={pos.qty:<8g} entry=${pos.avg_entry_price:<8.2f} "
                f"curr=${pos.current_price:<8.2f} P/L=${pos.unrealized_pl:+,.2f}"
            )
        print()
        return 0

    runner = DailyBotRunner(config, broker)

    if args.command == "once":
        actions = runner.run_once(dry_run=args.dry_run, only_if_market_open=args.only_if_open)
        print(f"Cycle finished: {len(actions)} action(s) executed (dry_run={args.dry_run}).")
        for a in actions:
            print(f"  {a.side:<4} {a.qty:g} {a.symbol} @ ${a.price:.2f} (RSI={a.rsi:.1f}) | {a.reason}")
        return 0

    if args.command == "run":
        runner.run_forever(dry_run=args.dry_run)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
