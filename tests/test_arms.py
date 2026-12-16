"""Tests for the 11 Floor 40/70 arms (baseline + trailing stop % + cross-under RSI levels)."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.arms import run_all_arms
from bot.broker import MarketClock
from bot.config import BotConfig, RiskConfig, StrategyConfig, load_config
from bot.strategy import evaluate_ceiling_exit


def _open_clock() -> MarketClock:
    now = datetime.now(timezone.utc)
    return MarketClock(timestamp=now, is_open=True, next_open=now, next_close=now + timedelta(minutes=10))


def _bars(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_config_loads_cash_sweep_arms():
    cfg = load_config("config.yaml")
    assert cfg.symbols == ["SPY", "QQQ", "IWM", "EFA", "GLD", "TLT", "DBC", "UUP"]
    assert cfg.risk.stop_loss_pct == 0.03
    assert cfg.risk.max_open_positions == 4
    assert cfg.risk.position_size_pct == 0.25
    assert [a.name for a in cfg.arms] == ["pos_4_recovery_tbill", "pos_4_recovery_spy"]
    assert [a.idle_cash_mode for a in cfg.arms] == ["tbill", "spy_trend_tbill"]
    assert all(
        a.rsi_oversold == 52.0 and a.require_rsi_recovery and a.max_open_positions == 4 and a.ceiling_stop_pct == 0.09
        for a in cfg.arms
    )


def test_trailing_stop_on_ceiling_and_persistence(tmp_path):
    cfg_t9 = StrategyConfig(
        mode="mean_reversion", rsi_overbought=70.0, ceiling_exit_mode="trail_on_ceiling", ceiling_stop_pct=0.09
    )
    ex, _, trig, peak = evaluate_ceiling_exit(cfg_t9, price=100.0, rsi=71.0, trend_sma=90.0)
    assert ex is False and trig is True and peak == 100.0
    ex, _, trig, peak = evaluate_ceiling_exit(
        cfg_t9, price=92.0, rsi=62.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is False
    ex, reason, _, _ = evaluate_ceiling_exit(
        cfg_t9, price=90.5, rsi=58.0, trend_sma=90.0, ceiling_triggered=trig, ceiling_peak=peak
    )
    assert ex is True and "9% trailing stop" in reason

    cfg = BotConfig(
        symbols=["SPY"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, use_trend_filter=False),
        risk=RiskConfig(position_size_pct=0.25, max_open_positions=4, stop_loss_pct=0.03, trailing_stop_pct=0.0),
    )

    dip = [100.0] * 10 + [98.0, 96.0, 94.0, 92.0, 90.0]
    bil = [91.5] * len(dip)
    store_file = tmp_path / "portfolio_state.json"
    dash_html = tmp_path / "live_dashboard.html"

    # Day 1: RSI is falling below 40 -> both recovery arms wait and sweep idle cash into BIL
    day1 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-03",
        bars_override={"SPY": _bars(dip), "BIL": _bars(bil)},
        clock_override=_open_clock(),
    )
    assert len(day1) == 2
    assert all(s.open_positions == 0 and s.cash == 0.0 for s in day1)
    saved1 = json.loads(store_file.read_text())
    assert saved1["arms"]["pos_4_recovery_tbill"]["sweep"]["symbol"] == "BIL"

    # Day 2: price bounces slightly (RSI turns up from <= 40) -> both arms unwind BIL and enter SPY
    day2 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-04",
        bars_override={"SPY": _bars(dip + [91.5]), "BIL": _bars(bil + [91.6])},
        clock_override=_open_clock(),
    )
    assert all(s.open_positions == 1 and s.cash == 0.0 for s in day2)

    # Day 3: sharp drop triggers 3% base stop-loss on both arms
    day3 = run_all_arms(
        cfg,
        store_path=store_file,
        live_dashboard_path=dash_html,
        initial_cash=10_000.0,
        trading_date_override="2025-03-05",
        bars_override={"SPY": _bars(dip + [91.5, 86.5]), "BIL": _bars(bil + [91.6, 91.7])},
        clock_override=_open_clock(),
    )
    assert all(s.open_positions == 0 for s in day3)


def test_atr_stop_loss_overrides_fixed_pct():
    from bot.risk import RiskManager

    rm = RiskManager(RiskConfig(stop_loss_pct=0.03, atr_stop_multiplier=2.0, trailing_stop_pct=0.0))
    # Entry 100, ATR 2.5 -> 2.0x ATR stop = 95.0 (so 96.0 holds even though it's -4% > 3% fixed)
    assert rm.check_exit_rules(entry_price=100.0, current_price=96.0, entry_atr=2.5).should_exit is False
    hit = rm.check_exit_rules(entry_price=100.0, current_price=94.9, entry_atr=2.5)
    assert hit.should_exit is True and "ATR stop-loss" in hit.reason
