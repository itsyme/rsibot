"""Alpaca broker wrapper for market data, account state, and order execution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from bot.config import BotConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AccountInfo:
    equity: float
    cash: float
    buying_power: float
    paper: bool


@dataclass(frozen=True)
class PositionInfo:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pl: float


@dataclass(frozen=True)
class MarketClock:
    timestamp: datetime
    is_open: bool
    next_open: datetime
    next_close: datetime


class AlpacaBroker:
    """Thin wrapper around alpaca-py for daily equities trading."""

    def __init__(self, config: BotConfig) -> None:
        if not config.alpaca_api_key or not config.alpaca_secret_key:
            raise ValueError(
                "Missing ALPACA_API_KEY or ALPACA_SECRET_KEY. "
                "Copy .env.example to .env and add your Alpaca credentials."
            )
        self.config = config
        self.paper = config.is_paper
        self._trading = TradingClient(
            api_key=config.alpaca_api_key,
            secret_key=config.alpaca_secret_key,
            paper=self.paper,
        )
        self._data = StockHistoricalDataClient(
            api_key=config.alpaca_api_key,
            secret_key=config.alpaca_secret_key,
        )

    def get_account(self) -> AccountInfo:
        acct = self._trading.get_account()
        return AccountInfo(
            equity=float(acct.equity),
            cash=float(acct.cash),
            buying_power=float(acct.buying_power),
            paper=self.paper,
        )

    def get_positions(self) -> dict[str, PositionInfo]:
        positions = self._trading.get_all_positions()
        result: dict[str, PositionInfo] = {}
        for pos in positions:
            result[pos.symbol] = PositionInfo(
                symbol=pos.symbol,
                qty=float(pos.qty),
                avg_entry_price=float(pos.avg_entry_price),
                current_price=float(pos.current_price),
                market_value=float(pos.market_value),
                unrealized_pl=float(pos.unrealized_pl),
            )
        return result

    def get_clock(self) -> MarketClock:
        clock = self._trading.get_clock()
        return MarketClock(
            timestamp=clock.timestamp,
            is_open=bool(clock.is_open),
            next_open=clock.next_open,
            next_close=clock.next_close,
        )

    def get_daily_bars(self, symbols: list[str], lookback_days: int = 350) -> dict[str, pd.DataFrame]:
        """Fetch daily OHLCV bars for the given symbols over the lookback window."""
        end = datetime.now(timezone.utc)
        # Pad calendar days to account for weekends & market holidays
        start = end - timedelta(days=int(lookback_days * 1.6) + 15)

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            adjustment="split",
        )
        barset = self._data.get_stock_bars(request)
        df_all = barset.df
        if df_all.empty:
            return {sym: pd.DataFrame() for sym in symbols}

        result: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            if sym in df_all.index.get_level_values(0):
                sym_df = df_all.loc[sym].copy()
                sym_df = sym_df.sort_index()
                sym_df.columns = [c.lower() for c in sym_df.columns]
                result[sym] = sym_df
            else:
                logger.warning("No daily bars returned from Alpaca for %s", sym)
                result[sym] = pd.DataFrame()
        return result

    def submit_market_buy(self, symbol: str, qty: float) -> str:
        """Submit a market BUY order and return the Alpaca order ID."""
        order = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        )
        resp = self._trading.submit_order(order_data=order)
        logger.info("Submitted BUY %s x %s (order_id=%s)", qty, symbol, resp.id)
        return str(resp.id)

    def submit_market_sell(self, symbol: str, qty: float) -> str:
        """Submit a market SELL order and return the Alpaca order ID."""
        order = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        resp = self._trading.submit_order(order_data=order)
        logger.info("Submitted SELL %s x %s (order_id=%s)", qty, symbol, resp.id)
        return str(resp.id)
