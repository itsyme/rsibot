"""Daily execution runner with persistent holdings, daily equity ledger, and live dashboard export."""

from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from bot.broker import AccountInfo, MarketClock, PositionInfo
from bot.config import BotConfig
from bot.ledger import HoldingState, PortfolioLedger
from bot.risk import RiskManager
from bot.strategy import DailyRSIStrategy, SignalAction, TradeSignal

logger = logging.getLogger(__name__)


class BrokerProtocol(Protocol):
    def get_account(self) -> AccountInfo: ...
    def get_positions(self) -> dict[str, PositionInfo]: ...
    def get_clock(self) -> MarketClock: ...
    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]: ...
    def submit_market_buy(self, symbol: str, qty: float) -> str: ...
    def submit_market_sell(self, symbol: str, qty: float) -> str: ...


@dataclass
class ExecutedAction:
    symbol: str
    side: str
    qty: float
    price: float
    rsi: float
    reason: str
    order_id: str
    dry_run: bool


class DailyBotRunner:
    """Evaluates daily RSI signals, persists holdings across days, and records daily equity."""

    def __init__(
        self,
        config: BotConfig,
        broker: BrokerProtocol,
        state_path: str | Path = "logs/portfolio_state.json",
        equity_csv_path: str | Path = "logs/equity_history.csv",
        live_dashboard_path: str | Path | None = "reports/live_dashboard.html",
    ) -> None:
        self.config = config
        self.broker = broker
        self.strategy = DailyRSIStrategy(config.strategy)
        self.risk = RiskManager(config.risk)
        self.ledger = PortfolioLedger(state_path=state_path, equity_csv_path=equity_csv_path)
        self.trade_log_path = Path(config.logging.trade_log_csv)
        self.live_dashboard_path = Path(live_dashboard_path) if live_dashboard_path else None

    def _append_trade_log(self, action: ExecutedAction) -> None:
        self.trade_log_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.trade_log_path.exists()
        with self.trade_log_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not file_exists:
                writer.writerow(
                    ["timestamp_utc", "mode", "dry_run", "symbol", "side", "qty", "price", "rsi", "order_id", "reason"]
                )
            writer.writerow(
                [
                    datetime.now(timezone.utc).isoformat(),
                    self.config.mode,
                    action.dry_run,
                    action.symbol,
                    action.side,
                    action.qty,
                    f"{action.price:.4f}",
                    f"{action.rsi:.2f}" if pd.notna(action.rsi) else "",
                    action.order_id,
                    action.reason,
                ]
            )

    def _refresh_live_dashboard(self) -> None:
        if self.live_dashboard_path is None:
            return
        try:
            from bot.dashboard import export_live_dashboard

            export_live_dashboard(
                state_path=self.ledger.state_path,
                equity_csv_path=self.ledger.equity_csv_path,
                trades_csv_path=self.trade_log_path,
                output_path=self.live_dashboard_path,
                strategy_mode=self.config.strategy.mode,
            )
        except Exception:
            logger.exception("Failed to refresh live dashboard at %s", self.live_dashboard_path)

    def run_once(
        self,
        dry_run: bool = False,
        only_if_market_open: bool = False,
        trading_date_override: str | None = None,
    ) -> list[ExecutedAction]:
        """Run one complete daily evaluation, execute orders, and persist portfolio state & daily equity."""
        clock = self.broker.get_clock()
        if only_if_market_open and not clock.is_open:
            logger.info("Market is currently closed (next open: %s). Skipping daily cycle.", clock.next_open)
            return []

        today_str = trading_date_override or clock.timestamp.date().isoformat()
        state = self.ledger.load_state()
        account = self.broker.get_account()
        positions = self.broker.get_positions()

        # Reconcile persisted holdings with broker (preserves entry_date & peak_price across days)
        self.ledger.sync_holdings(state, positions, today_str=today_str)

        lookback = max(self.config.strategy.trend_sma_period, self.config.strategy.rsi_period) + 30
        bars_by_symbol = self.broker.get_daily_bars(self.config.symbols, lookback_days=lookback)

        actions: list[ExecutedAction] = []
        buy_candidates: list[TradeSignal] = []

        # Phase 1: Evaluate all symbols, execute SELLs first (risk exits + strategy exits)
        for symbol in self.config.symbols:
            bars = bars_by_symbol.get(symbol, pd.DataFrame())
            pos = positions.get(symbol)
            has_pos = pos is not None

            signal = self.strategy.evaluate(symbol, bars, has_open_position=has_pos)
            logger.info(
                "[%s] price=%.2f rsi=%s action=%s | %s",
                symbol,
                signal.price,
                f"{signal.rsi:.1f}" if pd.notna(signal.rsi) else "N/A",
                signal.action.value,
                signal.reason,
            )

            if has_pos and pos is not None:
                current_price = signal.price if signal.price > 0 else pos.current_price
                holding = state.holdings[symbol]
                holding.peak_price = max(holding.peak_price, current_price)
                holding.last_price = current_price

                risk_check = self.risk.check_exit_rules(
                    entry_price=pos.avg_entry_price,
                    current_price=current_price,
                    highest_price_since_entry=holding.peak_price,
                )

                should_sell = risk_check.should_exit or signal.action == SignalAction.SELL
                if should_sell:
                    sell_reason = risk_check.reason if risk_check.should_exit else signal.reason
                    order_id = "DRY_RUN"
                    if not dry_run:
                        order_id = self.broker.submit_market_sell(symbol, pos.qty)
                    action = ExecutedAction(
                        symbol=symbol,
                        side="SELL",
                        qty=pos.qty,
                        price=current_price,
                        rsi=signal.rsi,
                        reason=sell_reason,
                        order_id=order_id,
                        dry_run=dry_run,
                    )
                    actions.append(action)
                    self._append_trade_log(action)
                    state.holdings.pop(symbol, None)
                    positions.pop(symbol, None)
            elif signal.action == SignalAction.BUY:
                buy_candidates.append(signal)

        # Phase 2: Rank BUY candidates by priority_score and open positions within risk limits
        buy_candidates.sort(key=lambda s: s.priority_score, reverse=True)
        available_cash = account.cash
        open_count = len(positions)

        for signal in buy_candidates:
            if not self.risk.can_open_new_position(open_count):
                logger.info(
                    "Skipping BUY %s: max_open_positions (%d) reached.",
                    signal.symbol,
                    self.config.risk.max_open_positions,
                )
                break

            qty = self.risk.calculate_order_quantity(
                equity=account.equity,
                available_cash=available_cash,
                price=signal.price,
            )
            if qty <= 0:
                logger.info("Skipping BUY %s: insufficient cash/notional (cash=%.2f).", signal.symbol, available_cash)
                continue

            order_id = "DRY_RUN"
            if not dry_run:
                order_id = self.broker.submit_market_buy(signal.symbol, qty)

            action = ExecutedAction(
                symbol=signal.symbol,
                side="BUY",
                qty=qty,
                price=signal.price,
                rsi=signal.rsi,
                reason=signal.reason,
                order_id=order_id,
                dry_run=dry_run,
            )
            actions.append(action)
            self._append_trade_log(action)

            available_cash -= qty * signal.price
            open_count += 1
            state.holdings[signal.symbol] = HoldingState(
                symbol=signal.symbol,
                qty=qty,
                avg_entry_price=signal.price,
                entry_date=today_str,
                peak_price=signal.price,
                last_price=signal.price,
                unrealized_pl=0.0,
            )

        # Phase 3: Persist updated holdings & daily equity snapshot for long-term tracking
        if not dry_run:
            post_account = self.broker.get_account()
            post_positions = self.broker.get_positions()
            self.ledger.sync_holdings(state, post_positions, today_str=today_str)
            snapshot = self.ledger.record_daily_snapshot(
                state=state,
                account=post_account,
                positions=post_positions,
                trading_date=today_str,
                orders_today=len(actions),
            )
            self.ledger.save_state(state)
            self._refresh_live_dashboard()
            logger.info(
                "Recorded daily snapshot %s: equity=$%s (cum %s%%, daily %s%%, %s open positions)",
                snapshot["date"],
                snapshot["equity"],
                snapshot["cum_return_pct"],
                snapshot["daily_return_pct"],
                snapshot["open_positions"],
            )

        return actions

    def run_forever(self, dry_run: bool = False) -> None:
        """Continuously wait for the daily execution window while US markets are open and trade once per day."""
        window_seconds = self.config.schedule.minutes_before_close * 60
        poll_seconds = self.config.schedule.poll_interval_seconds

        logger.info(
            "Starting persistent daily RSI bot loop (mode=%s, strategy=%s, dry_run=%s). "
            "Executes once per open trading day %d min before US market close.",
            self.config.mode,
            self.config.strategy.mode,
            dry_run,
            self.config.schedule.minutes_before_close,
        )

        while True:
            try:
                clock = self.broker.get_clock()
                today_str = clock.timestamp.date().isoformat()
                persisted_last_run = self.ledger.load_state().last_run_date

                if clock.is_open and persisted_last_run != today_str:
                    seconds_to_close = (clock.next_close - clock.timestamp).total_seconds()
                    if 0 < seconds_to_close <= window_seconds:
                        logger.info("Entered daily execution window (%.0fs to close). Running cycle...", seconds_to_close)
                        actions = self.run_once(dry_run=dry_run)
                        logger.info("Daily cycle complete. %d order(s) processed.", len(actions))
                    else:
                        logger.debug("Market open; %.1f min until close.", seconds_to_close / 60.0)
                else:
                    logger.debug(
                        "Waiting for next trading session (is_open=%s, last_run=%s).",
                        clock.is_open,
                        persisted_last_run,
                    )
            except KeyboardInterrupt:
                logger.info("Shutdown requested by user.")
                break
            except Exception:
                logger.exception("Error during daily loop iteration; will retry next poll.")

            time.sleep(poll_seconds)
