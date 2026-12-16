"""Tests for multi-day persistent holdings, daily equity history, and live dashboard export."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.broker import MarketClock
from bot.config import BotConfig, LoggingConfig, RiskConfig, StrategyConfig
from bot.ledger import PortfolioLedger
from bot.paper_broker import LocalPaperBroker
from bot.runner import DailyBotRunner


class DeterministicLocalBroker(LocalPaperBroker):
    """LocalPaperBroker subclass with injectable bars and market-open state for multi-day tests."""

    def __init__(self, ledger_path, initial_cash=100_000.0, market_open=True):
        super().__init__(ledger_path=ledger_path, initial_cash=initial_cash)
        self.market_open = market_open
        self.injected_bars: dict[str, pd.DataFrame] = {}

    def get_clock(self) -> MarketClock:
        now = datetime.now(timezone.utc)
        return MarketClock(
            timestamp=now,
            is_open=self.market_open,
            next_open=now + timedelta(hours=1),
            next_close=now + timedelta(minutes=10),
        )

    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]:
        for sym, df in self.injected_bars.items():
            if not df.empty:
                self.set_price(sym, float(df["close"].iloc[-1]))
        return {s: self.injected_bars[s] for s in symbols if s in self.injected_bars}


def _bars(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_holdings_and_equity_persist_across_days_and_restarts(tmp_path):
    broker_file = tmp_path / "paper_broker.json"
    state_file = tmp_path / "portfolio_state.json"
    equity_csv = tmp_path / "equity_history.csv"
    trades_csv = tmp_path / "trades.csv"
    live_html = tmp_path / "live_dashboard.html"

    cfg = BotConfig(
        symbols=["AAPL"],
        strategy=StrategyConfig(mode="mean_reversion", rsi_period=5, rsi_oversold=30.0, rsi_overbought=70.0),
        risk=RiskConfig(position_size_pct=0.20, max_open_positions=5, stop_loss_pct=0.10, trailing_stop_pct=0.15),
        logging=LoggingConfig(trade_log_csv=str(trades_csv)),
    )

    # --- DAY 1: Oversold dip triggers BUY ---
    b1 = DeterministicLocalBroker(broker_file, initial_cash=100_000.0, market_open=True)
    b1.injected_bars = {"AAPL": _bars([100.0] * 10 + [95.0, 90.0, 85.0, 80.0, 75.0, 70.0])}
    r1 = DailyBotRunner(cfg, b1, state_path=state_file, equity_csv_path=equity_csv, live_dashboard_path=live_html)

    actions_d1 = r1.run_once(trading_date_override="2025-02-03")
    assert len(actions_d1) == 1 and actions_d1[0].side == "BUY"
    assert live_html.exists()

    # --- DAY 2: Brand-new broker & runner instances (simulating restart next trading day) ---
    # Price rebounds mildly (RSI still neutral -> HOLD); holdings MUST persist with Day 1 entry_date
    b2 = DeterministicLocalBroker(broker_file, initial_cash=100_000.0, market_open=True)
    b2.injected_bars = {"AAPL": _bars([100.0] * 10 + [95.0, 90.0, 85.0, 80.0, 75.0, 70.0, 76.0])}
    r2 = DailyBotRunner(cfg, b2, state_path=state_file, equity_csv_path=equity_csv, live_dashboard_path=live_html)

    actions_d2 = r2.run_once(trading_date_override="2025-02-04")
    assert actions_d2 == []  # Still holding
    state_after_d2 = PortfolioLedger(state_file, equity_csv).load_state()
    assert "AAPL" in state_after_d2.holdings
    assert state_after_d2.holdings["AAPL"].entry_date == "2025-02-03"
    assert state_after_d2.holdings["AAPL"].peak_price == 76.0
    assert state_after_d2.last_run_date == "2025-02-04"

    # --- DAY 3: Strong rally pushes RSI >= 70 -> SELL persistent holding at a profit ---
    b3 = DeterministicLocalBroker(broker_file, initial_cash=100_000.0, market_open=True)
    b3.injected_bars = {"AAPL": _bars([70.0] * 10 + [76.0, 82.0, 88.0, 94.0, 100.0, 106.0])}
    r3 = DailyBotRunner(cfg, b3, state_path=state_file, equity_csv_path=equity_csv, live_dashboard_path=live_html)

    actions_d3 = r3.run_once(trading_date_override="2025-02-05")
    assert len(actions_d3) == 1 and actions_d3[0].side == "SELL"

    ledger = PortfolioLedger(state_file, equity_csv)
    final_state = ledger.load_state()
    history = ledger.load_equity_history()
    assert final_state.holdings == {}
    assert len(history) == 3
    assert [row["date"] for row in history] == ["2025-02-03", "2025-02-04", "2025-02-05"]
    assert float(history[-1]["equity"]) > 100_000.0
    assert "__LIVE_DATA__" not in live_html.read_text(encoding="utf-8")


def test_only_if_market_open_skips_when_closed(tmp_path):
    cfg = BotConfig(
        symbols=["AAPL"],
        logging=LoggingConfig(trade_log_csv=str(tmp_path / "trades.csv")),
    )
    b = DeterministicLocalBroker(tmp_path / "paper.json", market_open=False)
    b.injected_bars = {"AAPL": _bars([100.0] * 20)}
    r = DailyBotRunner(
        cfg,
        b,
        state_path=tmp_path / "state.json",
        equity_csv_path=tmp_path / "eq.csv",
        live_dashboard_path=None,
    )
    assert r.run_once(only_if_market_open=True) == []
    assert not (tmp_path / "eq.csv").exists()
