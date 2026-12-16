"""Dashboard data exporter and standalone HTML report generator."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bot.backtest import BacktestResult, compare_strategies
from bot.config import BotConfig, VALID_STRATEGY_MODES
from bot.indicators import add_indicators
from bot.strategy import DailyRSIStrategy


def _downsample_series(series: pd.Series, max_points: int = 320) -> list[dict]:
    """Convert a DatetimeIndex Series to JSON-friendly [{d, v}] points, downsampling if very long."""
    if series.empty:
        return []
    step = max(1, len(series) // max_points)
    sliced = series.iloc[::step]
    if sliced.index[-1] != series.index[-1]:
        sliced = pd.concat([sliced, series.iloc[[-1]]])
    return [{"d": dt.strftime("%Y-%m-%d"), "v": round(float(val), 2)} for dt, val in sliced.items()]


def _serialize_backtest(res: BacktestResult) -> dict:
    running_max = res.equity_curve.cummax()
    dd_series = (res.equity_curve / running_max - 1.0) * 100.0
    return {
        "mode": res.strategy_mode,
        "initial_capital": round(res.initial_capital, 2),
        "final_equity": round(res.final_equity, 2),
        "total_return_pct": round(res.total_return_pct, 2),
        "cagr_pct": round(res.cagr_pct, 2),
        "sharpe_ratio": round(res.sharpe_ratio, 2),
        "max_drawdown_pct": round(res.max_drawdown_pct, 2),
        "total_trades": res.total_trades,
        "win_rate_pct": round(res.win_rate_pct, 1),
        "avg_trade_return_pct": round(res.avg_trade_return_pct, 2),
        "equity_curve": _downsample_series(res.equity_curve),
        "drawdown_curve": _downsample_series(dd_series),
        "trades": [
            {
                "symbol": t.symbol,
                "entry_date": t.entry_date.strftime("%Y-%m-%d"),
                "exit_date": t.exit_date.strftime("%Y-%m-%d"),
                "qty": round(float(t.qty), 4),
                "entry_price": round(float(t.entry_price), 2),
                "exit_price": round(float(t.exit_price), 2),
                "pnl": round(float(t.pnl), 2),
                "return_pct": round(float(t.return_pct), 2),
                "exit_reason": t.exit_reason,
            }
            for t in res.trades
        ],
    }


def build_dashboard_payload(
    config: BotConfig,
    bars_by_symbol: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    data_source: str = "Yahoo Finance Daily Bars",
) -> dict:
    """Compute backtests for all 3 modes, SPY benchmark, and latest watchlist RSI snapshots."""
    results = compare_strategies(config, bars_by_symbol, initial_capital=initial_capital)
    strategies_map = {r.strategy_mode: _serialize_backtest(r) for r in results}

    # Build benchmark curve (SPY if present, else first symbol)
    bench_symbol = "SPY" if "SPY" in bars_by_symbol and not bars_by_symbol["SPY"].empty else next(iter(bars_by_symbol))
    bench_df = bars_by_symbol[bench_symbol].sort_index()
    bench_close = bench_df["close"].astype(float)
    bench_equity = (bench_close / float(bench_close.iloc[0])) * initial_capital
    bench_dd = (bench_equity / bench_equity.cummax() - 1.0) * 100.0

    # Latest watchlist snapshot per symbol across all 3 strategy modes
    watchlist: list[dict] = []
    for sym in config.symbols:
        df = bars_by_symbol.get(sym)
        if df is None or df.empty:
            continue
        ind = add_indicators(
            df.sort_index(),
            rsi_period=config.strategy.rsi_period,
            trend_sma_period=config.strategy.trend_sma_period,
        )
        latest = ind.iloc[-1]
        prev = ind.iloc[-2] if len(ind) >= 2 else latest
        price = float(latest["close"])
        prev_close = float(prev["close"])
        chg_pct = ((price / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
        rsi = None if pd.isna(latest["rsi"]) else round(float(latest["rsi"]), 1)
        sma = None if pd.isna(latest["trend_sma"]) else round(float(latest["trend_sma"]), 2)

        signals_by_mode: dict[str, dict] = {}
        for mode in VALID_STRATEGY_MODES:
            strat = DailyRSIStrategy(replace(config.strategy, mode=mode))
            sig = strat.evaluate(sym, df.sort_index(), has_open_position=False)
            signals_by_mode[mode] = {"action": sig.action.value, "reason": sig.reason}

        watchlist.append(
            {
                "symbol": sym,
                "as_of": ind.index[-1].strftime("%Y-%m-%d"),
                "price": round(price, 2),
                "change_pct": round(chg_pct, 2),
                "rsi": rsi,
                "trend_sma": sma,
                "uptrend": bool(sma is not None and price > sma),
                "signals": signals_by_mode,
            }
        )

    dates = results[0].equity_curve.index
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data_source": data_source,
        "default_mode": config.strategy.mode,
        "start_date": dates[0].strftime("%Y-%m-%d"),
        "end_date": dates[-1].strftime("%Y-%m-%d"),
        "initial_capital": round(initial_capital, 2),
        "symbols": config.symbols,
        "params": {
            "rsi_period": config.strategy.rsi_period,
            "rsi_oversold": config.strategy.rsi_oversold,
            "rsi_overbought": config.strategy.rsi_overbought,
            "rsi_momentum_entry": config.strategy.rsi_momentum_entry,
            "rsi_momentum_exit": config.strategy.rsi_momentum_exit,
            "trend_sma_period": config.strategy.trend_sma_period,
            "position_size_pct": config.risk.position_size_pct,
            "max_open_positions": config.risk.max_open_positions,
            "stop_loss_pct": config.risk.stop_loss_pct,
            "trailing_stop_pct": config.risk.trailing_stop_pct,
        },
        "benchmark": {
            "symbol": bench_symbol,
            "final_equity": round(float(bench_equity.iloc[-1]), 2),
            "total_return_pct": round((float(bench_equity.iloc[-1]) / initial_capital - 1.0) * 100.0, 2),
            "max_drawdown_pct": round(float(bench_dd.min()), 2),
            "equity_curve": _downsample_series(bench_equity),
            "drawdown_curve": _downsample_series(bench_dd),
        },
        "strategies": strategies_map,
        "watchlist": watchlist,
    }


def render_dashboard_html(payload: dict, template_path: str | Path | None = None) -> str:
    """Inject JSON payload into the standalone HTML dashboard template."""
    if template_path is None:
        template_path = Path(__file__).parent / "dashboard_template.html"
    template = Path(template_path).read_text(encoding="utf-8")
    json_blob = json.dumps(payload, separators=(",", ":"))
    return template.replace("__DASHBOARD_DATA__", json_blob)


def export_live_dashboard(
    state_path: str | Path = "logs/portfolio_state.json",
    equity_csv_path: str | Path = "logs/equity_history.csv",
    trades_csv_path: str | Path = "logs/trades.csv",
    output_path: str | Path = "reports/live_dashboard.html",
    strategy_mode: str = "momentum_pullback",
) -> Path:
    """Generate a self-contained HTML live performance tracker from persistent daily logs."""
    import csv

    state_file = Path(state_path)
    equity_file = Path(equity_csv_path)
    trades_file = Path(trades_csv_path)

    state_data: dict = {}
    if state_file.exists():
        state_data = json.loads(state_file.read_text(encoding="utf-8"))

    equity_rows: list[dict] = []
    if equity_file.exists():
        with equity_file.open("r", newline="", encoding="utf-8") as fh:
            equity_rows = list(csv.DictReader(fh))

    trade_rows: list[dict] = []
    if trades_file.exists():
        with trades_file.open("r", newline="", encoding="utf-8") as fh:
            trade_rows = list(csv.DictReader(fh))

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "strategy_mode": strategy_mode,
        "initial_equity": state_data.get("initial_equity") or 100_000.0,
        "peak_equity": state_data.get("peak_equity") or 100_000.0,
        "last_run_date": state_data.get("last_run_date") or "Never",
        "holdings": list(state_data.get("holdings", {}).values()),
        "equity_history": equity_rows,
        "trades": trade_rows[-200:],
    }

    template_path = Path(__file__).parent / "live_dashboard_template.html"
    html = template_path.read_text(encoding="utf-8").replace(
        "__LIVE_DATA__", json.dumps(payload, separators=(",", ":"))
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def export_arms_dashboard(
    config: BotConfig,
    arms_root: str | Path = "logs/arms",
    output_path: str | Path = "reports/live_dashboard.html",
) -> Path:
    """Generate a unified interactive HTML dashboard comparing all configured aggressiveness arms."""
    import csv

    root = Path(arms_root)
    arms_payload: list[dict] = []

    for arm in config.arms:
        arm_dir = root / arm.name
        state_file = arm_dir / "portfolio_state.json"
        equity_file = arm_dir / "equity_history.csv"
        trades_file = arm_dir / "trades.csv"

        state_data: dict = {}
        if state_file.exists():
            state_data = json.loads(state_file.read_text(encoding="utf-8"))

        equity_rows: list[dict] = []
        if equity_file.exists():
            with equity_file.open("r", newline="", encoding="utf-8") as fh:
                equity_rows = list(csv.DictReader(fh))

        trade_rows: list[dict] = []
        if trades_file.exists():
            with trades_file.open("r", newline="", encoding="utf-8") as fh:
                trade_rows = list(csv.DictReader(fh))

        latest = equity_rows[-1] if equity_rows else None
        initial_eq = float(state_data.get("initial_equity") or 100_000.0)
        current_eq = float(latest["equity"]) if latest else initial_eq
        cum_ret = float(latest["cum_return_pct"]) if latest else 0.0
        daily_pl = float(latest["daily_pl"]) if latest else 0.0
        max_dd = min((float(r["drawdown_pct"]) for r in equity_rows), default=0.0)

        arms_payload.append(
            {
                "name": arm.name,
                "label": arm.label,
                "description": arm.description,
                "rsi_oversold": arm.rsi_oversold,
                "rsi_overbought": arm.rsi_overbought,
                "mode": arm.mode or config.strategy.mode,
                "initial_equity": initial_eq,
                "current_equity": current_eq,
                "cum_return_pct": cum_ret,
                "daily_pl": daily_pl,
                "max_drawdown_pct": max_dd,
                "last_run_date": state_data.get("last_run_date") or "Never",
                "holdings": list(state_data.get("holdings", {}).values()),
                "equity_history": equity_rows,
                "trades": trade_rows[-100:],
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "symbols": config.symbols,
        "strategy_mode": config.strategy.mode,
        "arms": arms_payload,
    }

    template_path = Path(__file__).parent / "arms_dashboard_template.html"
    html = template_path.read_text(encoding="utf-8").replace(
        "__ARMS_DATA__", json.dumps(payload, separators=(",", ":"))
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


