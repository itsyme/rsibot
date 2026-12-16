"""Multi-arm daily runner: executes 5 aggressiveness arms in parallel with isolated persistent portfolios."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

from bot.backtest import fetch_yfinance_bars
from bot.broker import AlpacaBroker, MarketClock
from bot.config import ArmConfig, BotConfig, LoggingConfig
from bot.dashboard import export_arms_dashboard
from bot.paper_broker import LocalPaperBroker
from bot.runner import DailyBotRunner, ExecutedAction

logger = logging.getLogger(__name__)


class _SharedBarsPaperBroker(LocalPaperBroker):
    """LocalPaperBroker backed by a single shared market-data fetch and clock across all arms."""

    def __init__(
        self,
        ledger_path: str | Path,
        shared_bars: dict[str, pd.DataFrame],
        shared_clock: MarketClock,
        initial_cash: float = 100_000.0,
    ) -> None:
        super().__init__(ledger_path=ledger_path, initial_cash=initial_cash)
        self._shared_bars = shared_bars
        self._shared_clock = shared_clock
        for sym, df in shared_bars.items():
            if not df.empty:
                self.set_price(sym, float(df["close"].iloc[-1]))

    def get_clock(self) -> MarketClock:
        return self._shared_clock

    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]:
        return {s: self._shared_bars.get(s, pd.DataFrame()) for s in symbols}


@dataclass
class ArmRunSummary:
    arm: ArmConfig
    actions: list[ExecutedAction]
    equity: float
    cash: float
    open_positions: int


def _fetch_shared_clock_and_bars(
    config: BotConfig,
    use_alpaca_data: bool = False,
) -> tuple[MarketClock, dict[str, pd.DataFrame]]:
    """Fetch US market clock and daily bars once so all arms share identical market data."""
    lookback = max(config.strategy.trend_sma_period, config.strategy.rsi_period) + 30
    if use_alpaca_data and config.alpaca_api_key and config.alpaca_secret_key:
        logger.info("Fetching shared market clock & daily bars from Alpaca...")
        alpaca = AlpacaBroker(config)
        return alpaca.get_clock(), alpaca.get_daily_bars(config.symbols, lookback_days=lookback)

    logger.info("Fetching shared market clock (US/Eastern) & daily bars from Yahoo Finance...")
    helper = LocalPaperBroker()
    clock = helper.get_clock()
    bars = helper.get_daily_bars(config.symbols, lookback_days=lookback)
    return clock, bars


def run_all_arms(
    config: BotConfig,
    arms_root: str | Path = "logs/arms",
    live_dashboard_path: str | Path | None = "reports/live_dashboard.html",
    initial_cash: float = 100_000.0,
    dry_run: bool = False,
    only_if_market_open: bool = False,
    use_alpaca_data: bool = False,
    trading_date_override: str | None = None,
    bars_override: dict[str, pd.DataFrame] | None = None,
    clock_override: MarketClock | None = None,
) -> list[ArmRunSummary]:
    """Execute one daily cycle across all configured aggressiveness arms with isolated persistent state."""
    root = Path(arms_root)

    if clock_override is not None and bars_override is not None:
        clock, shared_bars = clock_override, bars_override
    else:
        clock, shared_bars = _fetch_shared_clock_and_bars(config, use_alpaca_data=use_alpaca_data)

    if only_if_market_open and not clock.is_open:
        logger.info("US market is closed (next open: %s). Skipping all %d arms.", clock.next_open, len(config.arms))
        return []

    summaries: list[ArmRunSummary] = []

    for arm in config.arms:
        arm_dir = root / arm.name
        arm_strategy = replace(
            config.strategy,
            mode=arm.mode or config.strategy.mode,
            rsi_oversold=arm.rsi_oversold,
            rsi_overbought=arm.rsi_overbought,
        )
        arm_cfg = replace(
            config,
            strategy=arm_strategy,
            logging=LoggingConfig(
                level=config.logging.level,
                trade_log_csv=str(arm_dir / "trades.csv"),
            ),
        )

        broker = _SharedBarsPaperBroker(
            ledger_path=arm_dir / "paper_broker.json",
            shared_bars=shared_bars,
            shared_clock=clock,
            initial_cash=initial_cash,
        )
        runner = DailyBotRunner(
            config=arm_cfg,
            broker=broker,
            state_path=arm_dir / "portfolio_state.json",
            equity_csv_path=arm_dir / "equity_history.csv",
            live_dashboard_path=None,  # Export one unified multi-arm dashboard at the end
        )

        logger.info(
            "=== Running arm [%s] (%s: oversold<=%.0f, overbought>=%.0f) ===",
            arm.name,
            arm.label,
            arm.rsi_oversold,
            arm.rsi_overbought,
        )
        actions = runner.run_once(
            dry_run=dry_run,
            only_if_market_open=only_if_market_open,
            trading_date_override=trading_date_override,
        )

        acct = broker.get_account()
        positions = broker.get_positions()
        summaries.append(
            ArmRunSummary(
                arm=arm,
                actions=actions,
                equity=acct.equity,
                cash=acct.cash,
                open_positions=len(positions),
            )
        )

    if not dry_run and live_dashboard_path is not None:
        export_arms_dashboard(
            config=config,
            arms_root=root,
            output_path=live_dashboard_path,
        )

    return summaries
