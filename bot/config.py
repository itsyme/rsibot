"""Configuration dataclasses and YAML/.env loader."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv

StrategyMode = Literal["momentum", "momentum_pullback", "mean_reversion"]
VALID_STRATEGY_MODES: tuple[str, ...] = ("momentum", "momentum_pullback", "mean_reversion")
CeilingExitMode = Literal["immediate", "trail_on_ceiling", "cross_under"]
VALID_CEILING_EXIT_MODES: tuple[str, ...] = ("immediate", "trail_on_ceiling", "cross_under")
IdleCashMode = Literal["none", "tbill", "spy_trend_tbill"]
VALID_IDLE_CASH_MODES: tuple[str, ...] = ("none", "tbill", "spy_trend_tbill")


@dataclass
class StrategyConfig:
    mode: StrategyMode = "momentum_pullback"
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    rsi_momentum_entry: float = 55.0
    rsi_momentum_exit: float = 45.0
    # Trend filter: require Close > SMA(trend_sma_period) before buying (used by momentum & momentum_pullback)
    use_trend_filter: bool = True
    trend_sma_period: int = 200
    pause_during_earnings: bool = False
    ceiling_exit_mode: CeilingExitMode = "immediate"
    ceiling_stop_pct: float = 0.02
    ceiling_crossunder_rsi: float | None = None
    require_rsi_recovery: bool = False
    idle_cash_mode: IdleCashMode = "none"
    idle_cash_etf: str = "BIL"

    def validate(self) -> None:
        if self.mode not in VALID_STRATEGY_MODES:
            raise ValueError(
                f"Invalid strategy.mode={self.mode!r}. Expected one of {VALID_STRATEGY_MODES}."
            )
        if self.rsi_period < 2:
            raise ValueError("strategy.rsi_period must be >= 2.")
        if not (0 < self.rsi_oversold < self.rsi_overbought < 100):
            raise ValueError("Must satisfy 0 < rsi_oversold < rsi_overbought < 100.")
        if not (0 < self.rsi_momentum_exit < self.rsi_momentum_entry < 100):
            raise ValueError("Must satisfy 0 < rsi_momentum_exit < rsi_momentum_entry < 100.")
        if self.trend_sma_period < 2:
            raise ValueError("strategy.trend_sma_period must be >= 2.")
        if self.ceiling_exit_mode not in VALID_CEILING_EXIT_MODES:
            raise ValueError(f"Invalid ceiling_exit_mode={self.ceiling_exit_mode!r}.")
        if not (0 < self.ceiling_stop_pct < 1):
            raise ValueError("strategy.ceiling_stop_pct must be in (0, 1).")
        if self.ceiling_crossunder_rsi is not None and not (0 < self.ceiling_crossunder_rsi <= self.rsi_overbought):
            raise ValueError("strategy.ceiling_crossunder_rsi must be in (0, rsi_overbought].")
        if self.idle_cash_mode not in VALID_IDLE_CASH_MODES:
            raise ValueError(f"Invalid idle_cash_mode={self.idle_cash_mode!r}.")


@dataclass
class RiskConfig:
    position_size_pct: float = 0.15
    max_open_positions: int = 5
    stop_loss_pct: float = 0.05
    take_profit_pct: float = 0.0
    trailing_stop_pct: float = 0.08
    min_order_notional: float = 50.0
    allow_fractional: bool = False
    atr_period: int = 14
    atr_stop_multiplier: float = 0.0

    def validate(self) -> None:
        if not (0 < self.position_size_pct <= 1.0):
            raise ValueError("risk.position_size_pct must be in (0, 1].")
        if self.max_open_positions < 1:
            raise ValueError("risk.max_open_positions must be >= 1.")
        if self.stop_loss_pct < 0 or self.stop_loss_pct >= 1:
            raise ValueError("risk.stop_loss_pct must be in [0, 1).")
        if self.take_profit_pct < 0:
            raise ValueError("risk.take_profit_pct must be >= 0.")
        if self.trailing_stop_pct < 0 or self.trailing_stop_pct >= 1:
            raise ValueError("risk.trailing_stop_pct must be in [0, 1).")
        if self.min_order_notional < 1.0:
            raise ValueError("risk.min_order_notional must be >= 1.0.")
        if self.atr_period < 2:
            raise ValueError("risk.atr_period must be >= 2.")
        if self.atr_stop_multiplier < 0:
            raise ValueError("risk.atr_stop_multiplier must be >= 0.")


@dataclass
class ScheduleConfig:
    minutes_before_close: int = 15
    poll_interval_seconds: int = 60

    def validate(self) -> None:
        if self.minutes_before_close < 1 or self.minutes_before_close > 360:
            raise ValueError("schedule.minutes_before_close must be between 1 and 360.")
        if self.poll_interval_seconds < 5:
            raise ValueError("schedule.poll_interval_seconds must be >= 5.")


@dataclass
class LoggingConfig:
    level: str = "INFO"
    trade_log_csv: str = "logs/trades.csv"


@dataclass
class ArmConfig:
    name: str
    label: str
    rsi_oversold: float
    rsi_overbought: float
    description: str = ""
    mode: StrategyMode | None = None
    pause_during_earnings: bool = False
    ceiling_exit_mode: CeilingExitMode = "immediate"
    ceiling_stop_pct: float = 0.02
    ceiling_crossunder_rsi: float | None = None
    max_open_positions: int | None = None
    position_size_pct: float | None = None
    stop_loss_pct: float | None = None
    atr_stop_multiplier: float | None = None
    require_rsi_recovery: bool = False
    idle_cash_mode: IdleCashMode = "none"
    idle_cash_etf: str = "BIL"

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("arm.name cannot be empty.")
        if not (0 < self.rsi_oversold < self.rsi_overbought < 100):
            raise ValueError(f"Arm {self.name!r}: must satisfy 0 < rsi_oversold < rsi_overbought < 100.")
        if self.mode is not None and self.mode not in VALID_STRATEGY_MODES:
            raise ValueError(f"Arm {self.name!r}: invalid mode {self.mode!r}.")
        if self.ceiling_exit_mode not in VALID_CEILING_EXIT_MODES:
            raise ValueError(f"Arm {self.name!r}: invalid ceiling_exit_mode {self.ceiling_exit_mode!r}.")
        if not (0 < self.ceiling_stop_pct < 1):
            raise ValueError(f"Arm {self.name!r}: ceiling_stop_pct must be in (0, 1).")
        if self.ceiling_crossunder_rsi is not None and not (0 < self.ceiling_crossunder_rsi <= self.rsi_overbought):
            raise ValueError(f"Arm {self.name!r}: ceiling_crossunder_rsi must be in (0, rsi_overbought].")
        if self.max_open_positions is not None and self.max_open_positions < 1:
            raise ValueError(f"Arm {self.name!r}: max_open_positions must be >= 1.")
        if self.position_size_pct is not None and not (0 < self.position_size_pct <= 1.0):
            raise ValueError(f"Arm {self.name!r}: position_size_pct must be in (0, 1].")
        if self.stop_loss_pct is not None and not (0.0 <= self.stop_loss_pct < 1.0):
            raise ValueError(f"Arm {self.name!r}: stop_loss_pct must be in [0, 1).")
        if self.atr_stop_multiplier is not None and self.atr_stop_multiplier < 0:
            raise ValueError(f"Arm {self.name!r}: atr_stop_multiplier must be >= 0.")
        if self.idle_cash_mode not in VALID_IDLE_CASH_MODES:
            raise ValueError(f"Arm {self.name!r}: invalid idle_cash_mode {self.idle_cash_mode!r}.")


def default_arms() -> list[ArmConfig]:
    return [
        ArmConfig(
            "pos_4_recovery_tbill",
            "Floor 52 — Recovery + T-Bill",
            52.0,
            70.0,
            "52/70 (9% Trail, 3% SL), RSI recovery, idle cash swept into BIL",
            ceiling_exit_mode="trail_on_ceiling",
            ceiling_stop_pct=0.09,
            max_open_positions=4,
            position_size_pct=0.25,
            require_rsi_recovery=True,
            idle_cash_mode="tbill",
        ),
        ArmConfig(
            "pos_4_recovery_spy",
            "Floor 52 — Recovery + SPY>200",
            52.0,
            70.0,
            "52/70 (9% Trail, 3% SL), RSI recovery, idle cash in SPY>200 else BIL",
            ceiling_exit_mode="trail_on_ceiling",
            ceiling_stop_pct=0.09,
            max_open_positions=4,
            position_size_pct=0.25,
            require_rsi_recovery=True,
            idle_cash_mode="spy_trend_tbill",
        ),
    ]


DEFAULT_SYMBOLS: list[str] = [
    "SPY", "QQQ", "IWM", "EFA", "GLD", "TLT", "DBC", "UUP",
]


@dataclass
class BotConfig:
    mode: Literal["paper", "live"] = "paper"
    symbols: list[str] = field(default_factory=lambda: list(DEFAULT_SYMBOLS))
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    arms: list[ArmConfig] = field(default_factory=default_arms)
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""

    def validate(self) -> None:
        if self.mode not in ("paper", "live"):
            raise ValueError("mode must be 'paper' or 'live'.")
        if not self.symbols:
            raise ValueError("symbols list cannot be empty.")
        self.symbols = [s.strip().upper() for s in self.symbols if s.strip()]
        self.strategy.validate()
        self.risk.validate()
        self.schedule.validate()
        seen_arms: set[str] = set()
        for arm in self.arms:
            arm.validate()
            if arm.name in seen_arms:
                raise ValueError(f"Duplicate arm name: {arm.name!r}")
            seen_arms.add(arm.name)

    @property
    def is_paper(self) -> bool:
        return self.mode != "live"


def load_config(config_path: str | Path = "config.yaml", env_path: str | Path | None = None) -> BotConfig:
    """Load configuration from YAML file and environment variables."""
    if env_path is not None:
        load_dotenv(env_path)
    else:
        load_dotenv()

    path = Path(config_path)
    raw: dict = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    strategy_raw = raw.get("strategy", {})
    risk_raw = raw.get("risk", {})
    schedule_raw = raw.get("schedule", {})
    logging_raw = raw.get("logging", {})
    arms_raw = raw.get("arms")
    arms = [ArmConfig(**a) for a in arms_raw] if arms_raw else default_arms()

    mode = raw.get("mode", "paper")
    env_paper = os.getenv("ALPACA_PAPER")
    if env_paper is not None and env_paper.strip().lower() in ("true", "1", "yes"):
        # Environment safeguard forces paper mode when explicitly set to true
        mode = "paper"

    cfg = BotConfig(
        mode=mode,
        symbols=raw.get("symbols", list(DEFAULT_SYMBOLS)),
        strategy=StrategyConfig(**strategy_raw),
        risk=RiskConfig(**risk_raw),
        schedule=ScheduleConfig(**schedule_raw),
        logging=LoggingConfig(**logging_raw),
        arms=arms,
        alpaca_api_key=os.getenv("ALPACA_API_KEY", ""),
        alpaca_secret_key=os.getenv("ALPACA_SECRET_KEY", ""),
    )
    cfg.validate()
    return cfg
