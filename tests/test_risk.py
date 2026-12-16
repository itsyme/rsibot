"""Tests for RiskManager position sizing and stop-loss / trailing-stop rules."""

from bot.config import RiskConfig
from bot.risk import RiskManager


def test_position_sizing_whole_shares():
    rm = RiskManager(RiskConfig(position_size_pct=0.20, min_order_notional=50.0, allow_fractional=False))
    # 20% of 10,000 = 2,000; at $150/share -> floor(2000/150) = 13 shares
    assert rm.calculate_order_quantity(equity=10_000, available_cash=5_000, price=150.0) == 13.0
    # Respects available_cash cap
    assert rm.calculate_order_quantity(equity=10_000, available_cash=350.0, price=150.0) == 2.0
    # Below minimum notional -> 0
    assert rm.calculate_order_quantity(equity=10_000, available_cash=40.0, price=20.0) == 0.0


def test_stop_loss_and_trailing_stop():
    rm = RiskManager(RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.20, trailing_stop_pct=0.08))

    # 6% drop triggers hard stop-loss
    res = rm.check_exit_rules(entry_price=100.0, current_price=94.0, highest_price_since_entry=100.0)
    assert res.should_exit and "Stop-loss" in res.reason

    # 21% gain triggers take-profit
    res_tp = rm.check_exit_rules(entry_price=100.0, current_price=121.0, highest_price_since_entry=121.0)
    assert res_tp.should_exit and "Take-profit" in res_tp.reason

    # Peaked at 115, pulled back > 8% (to 105 < 105.8) -> trailing stop
    res_trail = rm.check_exit_rules(entry_price=100.0, current_price=105.0, highest_price_since_entry=115.0)
    assert res_trail.should_exit and "Trailing stop" in res_trail.reason

    # Within all bounds -> stay in trade
    res_ok = rm.check_exit_rules(entry_price=100.0, current_price=110.0, highest_price_since_entry=115.0)
    assert not res_ok.should_exit
