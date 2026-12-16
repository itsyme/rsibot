"""Position sizing and exit risk controls (stop-loss, take-profit, trailing stop)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from bot.config import RiskConfig


@dataclass(frozen=True)
class RiskExitCheck:
    should_exit: bool
    reason: str = ""


class RiskManager:
    """Computes position sizes and evaluates stop-loss / take-profit / trailing-stop exits."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def can_open_new_position(self, current_open_positions: int) -> bool:
        return current_open_positions < self.config.max_open_positions

    def calculate_order_quantity(
        self,
        equity: float,
        available_cash: float,
        price: float,
    ) -> float:
        """Return share quantity to buy (0 if order is below minimum notional)."""
        if price <= 0 or equity <= 0 or available_cash <= 0:
            return 0.0

        target_notional = min(equity * self.config.position_size_pct, available_cash)
        if target_notional < self.config.min_order_notional:
            return 0.0

        if self.config.allow_fractional:
            qty = round(target_notional / price, 4)
            return qty if qty * price >= self.config.min_order_notional else 0.0

        qty = float(math.floor(target_notional / price))
        if qty < 1.0 or qty * price < self.config.min_order_notional:
            return 0.0
        return qty

    def check_exit_rules(
        self,
        entry_price: float,
        current_price: float,
        highest_price_since_entry: float | None = None,
        entry_atr: float | None = None,
    ) -> RiskExitCheck:
        """Check whether stop-loss (ATR or fixed %), take-profit, or trailing stop has been triggered."""
        if entry_price <= 0 or current_price <= 0:
            return RiskExitCheck(False)

        if self.config.atr_stop_multiplier > 0 and entry_atr is not None and entry_atr > 0:
            stop_price = entry_price - (self.config.atr_stop_multiplier * entry_atr)
            if current_price <= stop_price:
                return RiskExitCheck(
                    True,
                    f"ATR stop-loss hit: {current_price:.2f} <= {stop_price:.2f} "
                    f"(-{self.config.atr_stop_multiplier:.1f}x ATR {entry_atr:.2f})",
                )
        elif self.config.stop_loss_pct > 0:
            stop_price = entry_price * (1.0 - self.config.stop_loss_pct)
            if current_price <= stop_price:
                return RiskExitCheck(
                    True,
                    f"Stop-loss hit: {current_price:.2f} <= {stop_price:.2f} (-{self.config.stop_loss_pct:.1%})",
                )

        if self.config.take_profit_pct > 0:
            tp_price = entry_price * (1.0 + self.config.take_profit_pct)
            if current_price >= tp_price:
                return RiskExitCheck(
                    True,
                    f"Take-profit hit: {current_price:.2f} >= {tp_price:.2f} (+{self.config.take_profit_pct:.1%})",
                )

        if self.config.trailing_stop_pct > 0 and highest_price_since_entry is not None:
            peak = max(highest_price_since_entry, entry_price)
            trail_price = peak * (1.0 - self.config.trailing_stop_pct)
            if current_price <= trail_price:
                return RiskExitCheck(
                    True,
                    f"Trailing stop hit: {current_price:.2f} <= {trail_price:.2f} "
                    f"(-{self.config.trailing_stop_pct:.1%} from peak {peak:.2f})",
                )

        return RiskExitCheck(False)
