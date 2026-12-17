"""Multi-arm daily runner backed by a single persistent JSON file (data/portfolio_state.json)."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bot.broker import AlpacaBroker, MarketClock
from bot.config import ArmConfig, BotConfig
from bot.dashboard import export_arms_dashboard
from bot.earnings import is_in_earnings_season
from bot.indicators import compute_atr
from bot.paper_broker import LocalPaperBroker
from bot.risk import RiskManager
from bot.runner import ExecutedAction
from bot.store import DEFAULT_STORE_PATH, JsonPortfolioStore
from bot.strategy import DailyRSIStrategy, SignalAction, TradeSignal, evaluate_ceiling_exit

logger = logging.getLogger(__name__)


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
    fetch_symbols = list(config.symbols)
    for arm in config.arms:
        if arm.idle_cash_mode != "none" and arm.idle_cash_etf not in fetch_symbols:
            fetch_symbols.append(arm.idle_cash_etf)
    if config.strategy.idle_cash_mode != "none" and config.strategy.idle_cash_etf not in fetch_symbols:
        fetch_symbols.append(config.strategy.idle_cash_etf)

    if use_alpaca_data and config.alpaca_api_key and config.alpaca_secret_key:
        logger.info("Fetching shared market clock & daily bars from Alpaca...")
        alpaca = AlpacaBroker(config)
        return alpaca.get_clock(), alpaca.get_daily_bars(fetch_symbols, lookback_days=lookback)

    logger.info("Fetching shared market clock (US/Eastern) & daily bars from Yahoo Finance...")
    helper = LocalPaperBroker()
    clock = helper.get_clock()
    bars = helper.get_daily_bars(fetch_symbols, lookback_days=lookback)
    return clock, bars


def _run_single_arm(
    arm: ArmConfig,
    arm_rec: dict,
    config: BotConfig,
    shared_bars: dict[str, pd.DataFrame],
    today_str: str,
    dry_run: bool,
) -> ArmRunSummary:
    arm_strategy = replace(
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
    strategy = DailyRSIStrategy(arm_strategy)
    risk = RiskManager(arm_risk)

    cash = float(arm_rec["cash"])
    holdings: dict[str, dict] = {k: dict(v) for k, v in arm_rec.get("holdings", {}).items()}
    sweep: dict | None = dict(arm_rec["sweep"]) if arm_rec.get("sweep") else None
    actions: list[ExecutedAction] = []
    buy_candidates: list[TradeSignal] = []

    # Phase 0: Mark-to-market & unwind prior idle-cash sweep into available cash for today's decisions
    if sweep is not None:
        s_sym = str(sweep["symbol"])
        s_bars = shared_bars.get(s_sym, pd.DataFrame())
        s_price = float(s_bars["close"].iloc[-1]) if not s_bars.empty else float(sweep.get("last_price", 0.0))
        cash += float(sweep["qty"]) * s_price
        sweep = None

    paused_today = arm.pause_during_earnings and is_in_earnings_season(today_str)
    if paused_today:
        logger.info("Arm [%s] paused for US earnings season (%s); marking holdings to market only.", arm.name, today_str)
        for symbol, h in holdings.items():
            bars = shared_bars.get(symbol, pd.DataFrame())
            if not bars.empty:
                px = float(bars["close"].iloc[-1])
                h["last_price"] = round(px, 4)
                h["peak_price"] = round(max(float(h.get("peak_price", h["avg_entry_price"])), px), 4)
                h["unrealized_pl"] = round((px - float(h["avg_entry_price"])) * float(h["qty"]), 2)
    else:
        # Phase 1: Evaluate all symbols, update peak prices, and process SELLs first
        for symbol in config.symbols:
            bars = shared_bars.get(symbol, pd.DataFrame())
            has_pos = symbol in holdings
            signal = strategy.evaluate(symbol, bars, has_open_position=has_pos)
            last_dt = bars.index[-1].strftime("%Y-%m-%d") if not bars.empty else "N/A"
            sma_txt = f"{signal.trend_sma:.2f}" if signal.trend_sma is not None else "NaN"
            rsi_txt = f"{signal.rsi:.1f}" if pd.notna(signal.rsi) else "NaN"
            logger.info(
                "  [%s] %s (%d bars, last=%s): close=%.2f, sma200=%s, rsi=%s -> %s (%s)",
                arm.name,
                symbol,
                len(bars),
                last_dt,
                signal.price,
                sma_txt,
                rsi_txt,
                signal.action.value,
                signal.reason,
            )

            if has_pos:
                h = holdings[symbol]
                current_price = signal.price if signal.price > 0 else float(h.get("last_price", h["avg_entry_price"]))
                h["last_price"] = round(current_price, 4)
                h["peak_price"] = round(max(float(h.get("peak_price", h["avg_entry_price"])), current_price), 4)
                h["unrealized_pl"] = round((current_price - float(h["avg_entry_price"])) * float(h["qty"]), 2)

                ceil_exit = False
                ceil_reason = ""
                trig = bool(h.get("ceiling_triggered", False))
                if pd.notna(signal.rsi):
                    ceil_exit, ceil_reason, trig, c_peak = evaluate_ceiling_exit(
                        config=arm_strategy,
                        price=current_price,
                        rsi=signal.rsi,
                        trend_sma=signal.trend_sma,
                        ceiling_triggered=trig,
                        ceiling_peak=float(h.get("ceiling_peak", 0.0)),
                    )
                    h["ceiling_triggered"] = trig
                    h["ceiling_peak"] = round(c_peak, 4)

                use_generic_trail = not (arm_strategy.ceiling_exit_mode == "trail_on_ceiling" and trig)
                risk_check = risk.check_exit_rules(
                    entry_price=float(h["avg_entry_price"]),
                    current_price=current_price,
                    highest_price_since_entry=float(h["peak_price"]) if use_generic_trail else None,
                    entry_atr=float(h["entry_atr"]) if h.get("entry_atr") is not None else None,
                )

                if risk_check.should_exit or ceil_exit:
                    reason = risk_check.reason if risk_check.should_exit else ceil_reason
                    qty = float(h["qty"])
                    order_id = "DRY_RUN" if dry_run else f"ARM-SELL-{uuid.uuid4().hex[:8]}"
                    action = ExecutedAction(
                        symbol=symbol,
                        side="SELL",
                        qty=qty,
                        price=current_price,
                        rsi=signal.rsi,
                        reason=reason,
                        order_id=order_id,
                        dry_run=dry_run,
                    )
                    actions.append(action)
                    cash += qty * current_price
                    del holdings[symbol]
            elif signal.action == SignalAction.BUY:
                buy_candidates.append(signal)

    # Mark-to-market equity before opening new positions
    invested_pre = sum(float(h["qty"]) * float(h["last_price"]) for h in holdings.values())
    equity_pre = cash + invested_pre

    # Phase 2: Rank BUY candidates and open new positions within risk limits
    buy_candidates.sort(key=lambda s: s.priority_score, reverse=True)
    for signal in buy_candidates:
        if not risk.can_open_new_position(len(holdings)):
            break
        qty = risk.calculate_order_quantity(equity=equity_pre, available_cash=cash, price=signal.price)
        if qty <= 0:
            continue
        cost = qty * signal.price
        if cost > cash + 1e-6:
            continue
        order_id = "DRY_RUN" if dry_run else f"ARM-BUY-{uuid.uuid4().hex[:8]}"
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
        cash -= cost
        s_bars = shared_bars.get(signal.symbol, pd.DataFrame())
        entry_atr: float | None = None
        if not s_bars.empty and len(s_bars) >= arm_risk.atr_period:
            atr_series = compute_atr(s_bars, period=arm_risk.atr_period)
            if pd.notna(atr_series.iloc[-1]):
                entry_atr = round(float(atr_series.iloc[-1]), 4)
        holdings[signal.symbol] = {
            "symbol": signal.symbol,
            "qty": qty,
            "avg_entry_price": round(signal.price, 4),
            "entry_date": today_str,
            "peak_price": round(signal.price, 4),
            "last_price": round(signal.price, 4),
            "entry_atr": entry_atr,
            "unrealized_pl": 0.0,
            "ceiling_triggered": False,
            "ceiling_peak": 0.0,
        }

    # Phase 2b: Sweep remaining idle cash into T-bills (BIL) or SPY>200-SMA
    if arm_strategy.idle_cash_mode != "none" and cash > 1e-6:
        target_sym: str | None = None
        if arm_strategy.idle_cash_mode == "tbill":
            target_sym = arm_strategy.idle_cash_etf
        elif arm_strategy.idle_cash_mode == "spy_trend_tbill":
            spy_bars = shared_bars.get("SPY", pd.DataFrame())
            sma_n = arm_strategy.trend_sma_period
            if not spy_bars.empty and len(spy_bars) >= sma_n:
                spy_close = float(spy_bars["close"].iloc[-1])
                spy_sma = float(spy_bars["close"].tail(sma_n).mean())
                if spy_close > spy_sma:
                    target_sym = "SPY"
            if target_sym is None:
                target_sym = arm_strategy.idle_cash_etf
        if target_sym:
            t_bars = shared_bars.get(target_sym, pd.DataFrame())
            if not t_bars.empty:
                t_price = float(t_bars["close"].iloc[-1])
                if t_price > 0:
                    sweep = {
                        "symbol": target_sym,
                        "qty": round(cash / t_price, 6),
                        "last_price": round(t_price, 4),
                        "market_value": round(cash, 2),
                    }
                    cash = 0.0

    # Phase 3: Compute end-of-day portfolio metrics and update arm_rec in memory
    sweep_value = float(sweep["market_value"]) if sweep is not None else 0.0
    invested = sum(float(h["qty"]) * float(h["last_price"]) for h in holdings.values()) + sweep_value
    unrealized_pl = sum(float(h.get("unrealized_pl", 0.0)) for h in holdings.values())
    equity = cash + invested

    if not dry_run:
        initial_eq = float(arm_rec.get("initial_equity") or equity)
        peak_eq = max(float(arm_rec.get("peak_equity") or initial_eq), equity, initial_eq)
        cum_return_pct = ((equity / initial_eq) - 1.0) * 100.0 if initial_eq > 0 else 0.0
        drawdown_pct = ((equity / peak_eq) - 1.0) * 100.0 if peak_eq > 0 else 0.0

        history: list[dict] = list(arm_rec.get("equity_history", []))
        prev_eq = initial_eq
        for row in reversed(history):
            if row["date"] != today_str:
                prev_eq = float(row["equity"])
                break
        daily_pl = equity - prev_eq
        daily_ret_pct = (daily_pl / prev_eq * 100.0) if prev_eq > 0 else 0.0

        snapshot = {
            "date": today_str,
            "equity": round(equity, 2),
            "cash": round(cash, 2),
            "invested": round(invested, 2),
            "unrealized_pl": round(unrealized_pl, 2),
            "daily_pl": round(daily_pl, 2),
            "daily_return_pct": round(daily_ret_pct, 3),
            "cum_return_pct": round(cum_return_pct, 3),
            "drawdown_pct": round(drawdown_pct, 3),
            "open_positions": len(holdings),
            "orders_today": len(actions),
            "holdings": sorted(holdings.keys()),
            "sweep": sweep["symbol"] if sweep is not None else None,
        }

        by_date = {r["date"]: r for r in history}
        by_date[today_str] = snapshot
        arm_rec["equity_history"] = [by_date[d] for d in sorted(by_date.keys())]
        arm_rec["cash"] = round(cash, 2)
        arm_rec["peak_equity"] = round(peak_eq, 2)
        arm_rec["last_run_date"] = today_str
        arm_rec["holdings"] = {k: holdings[k] for k in sorted(holdings.keys())}
        arm_rec["sweep"] = sweep

        trades_list: list[dict] = list(arm_rec.get("trades", []))
        now_iso = datetime.now(timezone.utc).isoformat()
        for a in actions:
            trades_list.append(
                {
                    "timestamp_utc": now_iso,
                    "date": today_str,
                    "symbol": a.symbol,
                    "side": a.side,
                    "qty": a.qty,
                    "price": round(a.price, 4),
                    "rsi": round(a.rsi, 2) if pd.notna(a.rsi) else None,
                    "order_id": a.order_id,
                    "reason": a.reason,
                }
            )
        arm_rec["trades"] = trades_list

    return ArmRunSummary(
        arm=arm,
        actions=actions,
        equity=equity,
        cash=cash,
        open_positions=len(holdings),
    )


def run_all_arms(
    config: BotConfig,
    store_path: str | Path = DEFAULT_STORE_PATH,
    live_dashboard_path: str | Path | None = "reports/live_dashboard.html",
    initial_cash: float = 10_000.0,
    dry_run: bool = False,
    only_if_market_open: bool = False,
    use_alpaca_data: bool = False,
    trading_date_override: str | None = None,
    bars_override: dict[str, pd.DataFrame] | None = None,
    clock_override: MarketClock | None = None,
) -> list[ArmRunSummary]:
    """Execute one daily cycle across all 5 aggressiveness arms, persisted in one JSON file."""
    if clock_override is not None and bars_override is not None:
        clock, shared_bars = clock_override, bars_override
    else:
        clock, shared_bars = _fetch_shared_clock_and_bars(config, use_alpaca_data=use_alpaca_data)

    if only_if_market_open and not clock.is_open:
        logger.info("US market is closed (next open: %s). Skipping all %d arms.", clock.next_open, len(config.arms))
        return []

    today_str = trading_date_override or clock.timestamp.date().isoformat()
    if trading_date_override is not None and bars_override is None:
        cutoff = pd.Timestamp(trading_date_override)
        shared_bars = {sym: df[df.index <= cutoff] for sym, df in shared_bars.items()}
    store = JsonPortfolioStore(store_path)
    data = store.load(config, initial_cash=initial_cash)

    summaries: list[ArmRunSummary] = []
    for arm in config.arms:
        logger.info(
            "=== Running arm [%s] (%s: oversold<=%.0f, overbought>=%.0f) ===",
            arm.name,
            arm.label,
            arm.rsi_oversold,
            arm.rsi_overbought,
        )
        summary = _run_single_arm(
            arm=arm,
            arm_rec=data["arms"][arm.name],
            config=config,
            shared_bars=shared_bars,
            today_str=today_str,
            dry_run=dry_run,
        )
        summaries.append(summary)

    if not dry_run:
        data["last_run_date"] = today_str
        store.save(data)
        if live_dashboard_path is not None:
            export_arms_dashboard(
                config=config,
                store_path=store_path,
                output_path=live_dashboard_path,
            )

    return summaries
