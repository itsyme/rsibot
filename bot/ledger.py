"""Persistent portfolio state, daily equity ledger, and live dashboard exporter."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bot.broker import AccountInfo, PositionInfo

logger = logging.getLogger(__name__)


@dataclass
class HoldingState:
    symbol: str
    qty: float
    avg_entry_price: float
    entry_date: str
    peak_price: float
    last_price: float
    unrealized_pl: float = 0.0


@dataclass
class PortfolioState:
    """Persistent state saved to JSON across daily runs and process restarts."""

    initial_equity: float | None = None
    peak_equity: float = 0.0
    last_run_date: str | None = None
    holdings: dict[str, HoldingState] = field(default_factory=dict)


class PortfolioLedger:
    """Persists holdings metadata across days and appends daily equity snapshots to CSV."""

    def __init__(
        self,
        state_path: str | Path = "logs/portfolio_state.json",
        equity_csv_path: str | Path = "logs/equity_history.csv",
    ) -> None:
        self.state_path = Path(state_path)
        self.equity_csv_path = Path(equity_csv_path)

    def load_state(self) -> PortfolioState:
        if not self.state_path.exists():
            return PortfolioState()
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            holdings: dict[str, HoldingState] = {}
            for sym, h in raw.get("holdings", {}).items():
                holdings[sym] = HoldingState(
                    symbol=sym,
                    qty=float(h["qty"]),
                    avg_entry_price=float(h["avg_entry_price"]),
                    entry_date=str(h["entry_date"]),
                    peak_price=float(h["peak_price"]),
                    last_price=float(h.get("last_price", h["avg_entry_price"])),
                    unrealized_pl=float(h.get("unrealized_pl", 0.0)),
                )
            return PortfolioState(
                initial_equity=raw.get("initial_equity"),
                peak_equity=float(raw.get("peak_equity", 0.0)),
                last_run_date=raw.get("last_run_date"),
                holdings=holdings,
            )
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Could not parse %s (%s); starting fresh state.", self.state_path, exc)
            return PortfolioState()

    def save_state(self, state: PortfolioState) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "initial_equity": state.initial_equity,
            "peak_equity": round(state.peak_equity, 4),
            "last_run_date": state.last_run_date,
            "holdings": {
                sym: {
                    "qty": h.qty,
                    "avg_entry_price": round(h.avg_entry_price, 4),
                    "entry_date": h.entry_date,
                    "peak_price": round(h.peak_price, 4),
                    "last_price": round(h.last_price, 4),
                    "unrealized_pl": round(h.unrealized_pl, 4),
                }
                for sym, h in sorted(state.holdings.items())
            },
        }
        tmp_path = self.state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.state_path)

    def sync_holdings(
        self,
        state: PortfolioState,
        broker_positions: dict[str, PositionInfo],
        today_str: str,
    ) -> None:
        """Reconcile persisted holdings with broker positions while preserving entry dates & peak prices."""
        updated: dict[str, HoldingState] = {}
        for sym, pos in broker_positions.items():
            prev = state.holdings.get(sym)
            entry_date = prev.entry_date if prev else today_str
            prev_peak = prev.peak_price if prev else pos.avg_entry_price
            peak_price = max(prev_peak, pos.avg_entry_price, pos.current_price)
            updated[sym] = HoldingState(
                symbol=sym,
                qty=pos.qty,
                avg_entry_price=pos.avg_entry_price,
                entry_date=entry_date,
                peak_price=peak_price,
                last_price=pos.current_price,
                unrealized_pl=pos.unrealized_pl,
            )
        state.holdings = updated

    def record_daily_snapshot(
        self,
        state: PortfolioState,
        account: AccountInfo,
        positions: dict[str, PositionInfo],
        trading_date: str,
        orders_today: int,
    ) -> dict:
        """Append or update today's end-of-day equity snapshot in logs/equity_history.csv."""
        if state.initial_equity is None or state.initial_equity <= 0:
            state.initial_equity = account.equity
        state.peak_equity = max(state.peak_equity, account.equity, state.initial_equity)

        invested = sum(p.market_value for p in positions.values())
        unrealized_pl = sum(p.unrealized_pl for p in positions.values())
        cum_return_pct = ((account.equity / state.initial_equity) - 1.0) * 100.0 if state.initial_equity > 0 else 0.0
        drawdown_pct = ((account.equity / state.peak_equity) - 1.0) * 100.0 if state.peak_equity > 0 else 0.0

        existing_rows = self.load_equity_history()
        prev_equity = state.initial_equity
        for row in reversed(existing_rows):
            if row["date"] != trading_date:
                prev_equity = float(row["equity"])
                break

        daily_pl = account.equity - prev_equity
        daily_return_pct = (daily_pl / prev_equity * 100.0) if prev_equity > 0 else 0.0

        snapshot = {
            "date": trading_date,
            "equity": f"{account.equity:.2f}",
            "cash": f"{account.cash:.2f}",
            "invested": f"{invested:.2f}",
            "unrealized_pl": f"{unrealized_pl:.2f}",
            "daily_pl": f"{daily_pl:.2f}",
            "daily_return_pct": f"{daily_return_pct:.3f}",
            "cum_return_pct": f"{cum_return_pct:.3f}",
            "drawdown_pct": f"{drawdown_pct:.3f}",
            "open_positions": str(len(positions)),
            "orders_today": str(orders_today),
            "holdings": ";".join(sorted(positions.keys())),
        }

        # Upsert by date so re-running on the same day updates today's row instead of duplicating
        by_date = {r["date"]: r for r in existing_rows}
        by_date[trading_date] = snapshot
        ordered = [by_date[d] for d in sorted(by_date.keys())]

        fieldnames = list(snapshot.keys())
        self.equity_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.equity_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ordered)

        state.last_run_date = trading_date
        return snapshot

    def load_equity_history(self) -> list[dict]:
        if not self.equity_csv_path.exists():
            return []
        with self.equity_csv_path.open("r", newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
