"""Single-file JSON store for persisting all 5 arms' holdings, cash, daily equity, and trades in Git."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from bot.config import ArmConfig, BotConfig

logger = logging.getLogger(__name__)

DEFAULT_STORE_PATH = Path("data/portfolio_state.json")


def _empty_arm_record(arm: ArmConfig, initial_cash: float) -> dict:
    return {
        "name": arm.name,
        "label": arm.label,
        "description": arm.description,
        "rsi_oversold": arm.rsi_oversold,
        "rsi_overbought": arm.rsi_overbought,
        "ceiling_exit_mode": arm.ceiling_exit_mode,
        "ceiling_stop_pct": arm.ceiling_stop_pct,
        "ceiling_crossunder_rsi": arm.ceiling_crossunder_rsi,
        "pause_during_earnings": arm.pause_during_earnings,
        "initial_equity": round(float(initial_cash), 2),
        "peak_equity": round(float(initial_cash), 2),
        "cash": round(float(initial_cash), 2),
        "last_run_date": None,
        "holdings": {},
        "equity_history": [],
        "trades": [],
    }


class JsonPortfolioStore:
    """Loads and atomically saves the entire multi-arm persistent portfolio in one JSON file."""

    def __init__(self, path: str | Path = DEFAULT_STORE_PATH) -> None:
        self.path = Path(path)

    def load(self, config: BotConfig, initial_cash: float = 10_000.0) -> dict:
        data: dict = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Could not parse %s (%s); initializing fresh JSON store.", self.path, exc)
                data = {}

        data.setdefault("updated_at_utc", None)
        data.setdefault("last_run_date", None)
        data["symbols"] = list(config.symbols)
        data["strategy_mode"] = config.strategy.mode
        arms_dict = data.setdefault("arms", {})

        for arm in config.arms:
            if arm.name not in arms_dict:
                arms_dict[arm.name] = _empty_arm_record(arm, initial_cash)
            else:
                rec = arms_dict[arm.name]
                rec["label"] = arm.label
                rec["description"] = arm.description
                rec["rsi_oversold"] = arm.rsi_oversold
                rec["rsi_overbought"] = arm.rsi_overbought
                rec["pause_during_earnings"] = arm.pause_during_earnings
                rec.setdefault("initial_equity", round(float(initial_cash), 2))
                rec.setdefault("peak_equity", rec["initial_equity"])
                rec.setdefault("cash", rec["initial_equity"])
                rec.setdefault("holdings", {})
                rec.setdefault("equity_history", [])
                rec.setdefault("trades", [])

        return data

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)
