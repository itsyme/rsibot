"""Persistent local paper broker for running daily simulated trading without API keys."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.backtest import fetch_yfinance_bars
from bot.broker import AccountInfo, MarketClock, PositionInfo

logger = logging.getLogger(__name__)
US_EASTERN = ZoneInfo("America/New_York")


class LocalPaperBroker:
    """Simulated equities broker that persists cash and holdings across days in JSON."""

    def __init__(
        self,
        ledger_path: str | Path = "logs/paper_broker.json",
        initial_cash: float = 100_000.0,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.initial_cash = float(initial_cash)
        self._last_prices: dict[str, float] = {}
        self._data = self._load()

    def _load(self) -> dict:
        if self.ledger_path.exists():
            try:
                return json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Corrupt %s; reinitializing local paper account.", self.ledger_path)
        return {"cash": self.initial_cash, "positions": {}}

    def _save(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        tmp.replace(self.ledger_path)

    def get_clock(self) -> MarketClock:
        """Compute US equities regular session clock (Mon–Fri, 09:30–16:00 ET)."""
        now_et = datetime.now(US_EASTERN)
        open_t = time(9, 30)
        close_t = time(16, 0)

        is_weekday = now_et.weekday() < 5
        is_open = is_weekday and (open_t <= now_et.time() < close_t)

        today_close = datetime.combine(now_et.date(), close_t, tzinfo=US_EASTERN)
        today_open = datetime.combine(now_et.date(), open_t, tzinfo=US_EASTERN)

        if is_open:
            next_close = today_close
            next_open = today_open + timedelta(days=1)
        elif is_weekday and now_et.time() < open_t:
            next_open = today_open
            next_close = today_close
        else:
            days_ahead = 1
            while (now_et.date() + timedelta(days=days_ahead)).weekday() >= 5:
                days_ahead += 1
            next_day = now_et.date() + timedelta(days=days_ahead)
            next_open = datetime.combine(next_day, open_t, tzinfo=US_EASTERN)
            next_close = datetime.combine(next_day, close_t, tzinfo=US_EASTERN)

        return MarketClock(
            timestamp=now_et.astimezone(timezone.utc),
            is_open=is_open,
            next_open=next_open.astimezone(timezone.utc),
            next_close=next_close.astimezone(timezone.utc),
        )

    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]:
        start_dt = (datetime.now(timezone.utc) - timedelta(days=int(lookback_days * 1.6) + 15)).strftime("%Y-%m-%d")
        bars = fetch_yfinance_bars(symbols, start=start_dt)
        for sym, df in bars.items():
            if not df.empty:
                self._last_prices[sym] = float(df["close"].iloc[-1])
        return bars

    def set_price(self, symbol: str, price: float) -> None:
        """Manually update cached mark-to-market price (useful in tests/simulations)."""
        self._last_prices[symbol] = float(price)

    def get_positions(self) -> dict[str, PositionInfo]:
        result: dict[str, PositionInfo] = {}
        for sym, pos in self._data.get("positions", {}).items():
            qty = float(pos["qty"])
            avg_px = float(pos["avg_entry_price"])
            curr_px = self._last_prices.get(sym, float(pos.get("last_price", avg_px)))
            pos["last_price"] = curr_px
            mv = qty * curr_px
            upl = (curr_px - avg_px) * qty
            result[sym] = PositionInfo(
                symbol=sym,
                qty=qty,
                avg_entry_price=avg_px,
                current_price=curr_px,
                market_value=mv,
                unrealized_pl=upl,
            )
        return result

    def get_account(self) -> AccountInfo:
        cash = float(self._data.get("cash", 0.0))
        positions = self.get_positions()
        equity = cash + sum(p.market_value for p in positions.values())
        return AccountInfo(equity=equity, cash=cash, buying_power=cash, paper=True)

    def submit_market_buy(self, symbol: str, qty: float) -> str:
        price = self._last_prices.get(symbol)
        if price is None or price <= 0:
            raise ValueError(f"No market price available for {symbol}.")
        cost = qty * price
        if cost > float(self._data["cash"]) + 1e-6:
            raise ValueError(f"Insufficient cash for BUY {qty} {symbol} (${cost:.2f}).")

        self._data["cash"] = float(self._data["cash"]) - cost
        positions = self._data.setdefault("positions", {})
        if symbol in positions:
            old_qty = float(positions[symbol]["qty"])
            old_avg = float(positions[symbol]["avg_entry_price"])
            new_qty = old_qty + qty
            new_avg = (old_qty * old_avg + qty * price) / new_qty
            positions[symbol] = {"qty": new_qty, "avg_entry_price": new_avg, "last_price": price}
        else:
            positions[symbol] = {"qty": qty, "avg_entry_price": price, "last_price": price}

        self._save()
        order_id = f"LOCAL-BUY-{uuid.uuid4().hex[:8]}"
        logger.info("Local paper BUY %g %s @ $%.2f (%s)", qty, symbol, price, order_id)
        return order_id

    def submit_market_sell(self, symbol: str, qty: float) -> str:
        positions = self._data.get("positions", {})
        if symbol not in positions:
            raise ValueError(f"No open local paper position for {symbol}.")
        price = self._last_prices.get(symbol, float(positions[symbol].get("last_price", positions[symbol]["avg_entry_price"])))
        held_qty = float(positions[symbol]["qty"])
        sell_qty = min(qty, held_qty)
        self._data["cash"] = float(self._data["cash"]) + sell_qty * price
        remaining = held_qty - sell_qty
        if remaining <= 1e-6:
            del positions[symbol]
        else:
            positions[symbol]["qty"] = remaining
            positions[symbol]["last_price"] = price

        self._save()
        order_id = f"LOCAL-SELL-{uuid.uuid4().hex[:8]}"
        logger.info("Local paper SELL %g %s @ $%.2f (%s)", sell_qty, symbol, price, order_id)
        return order_id
