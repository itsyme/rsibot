# Daily RSI Trading Bot (Alpaca)

An automated US stocks/ETFs trading bot built for **Alpaca** (`alpaca-py`) with built-in risk management, paper/live execution modes, trade journaling, and a historical backtester.

## Momentum vs. "Buy Low RSI, Sell High RSI"

You can switch between all three daily RSI strategies in [`config.yaml`](config.yaml) (`strategy.mode`):

| Mode | Buy Rule | Sell Rule | Trading Style |
| :--- | :--- | :--- | :--- |
| **`momentum_pullback`** *(default)* | Price > 200-day SMA **AND** RSI ≤ 30 | RSI ≥ 70 **OR** price < 200-day SMA | **Buy low, sell high in an uptrend** (combines momentum trend-following with oversold dip entries) |
| **`momentum`** | Price > 200-day SMA **AND** RSI crosses **above** 55 | RSI drops **below** 45 | **Classic momentum breakout** (buys strength, rides trend, exits when momentum fades) |
| **`mean_reversion`** | RSI ≤ 30 | RSI ≥ 70 | **Pure buy low / sell high** (no trend filter) |

All three modes also enforce `risk` rules (stop-loss, optional take-profit, trailing stop-loss, position sizing, and max open positions).

## Quick Start

### 1. Activate the virtual environment
```bash
cd /home/antigravity/rsi-trading-bot
source .venv/bin/activate
```

### 2. Backtest & generate the interactive dashboard (no API key needed)
```bash
python main.py backtest --start 2021-01-01 --compare
python main.py dashboard --start 2021-01-01 --output reports/dashboard.html
```

### 3. Configure Alpaca paper trading keys
```bash
cp .env.example .env
# Edit .env with your Alpaca Paper API Key & Secret from https://app.alpaca.markets
```

### 4. Check account status or run a dry-run cycle
```bash
python main.py status
python main.py once --dry-run
```

### 5. Run daily when the US market is open (persistent holdings & equity tracking)

Holdings, entry dates, trailing-stop peaks, and daily performance are automatically persisted across days in:
- `logs/portfolio_state.json` — open holdings metadata, peak prices, and last run date (prevents duplicate same-day runs across restarts)
- `logs/equity_history.csv` — daily end-of-day equity, cash, daily P/L, cumulative return %, and drawdown %
- `logs/trades.csv` — every executed order
- `reports/live_dashboard.html` — auto-refreshed HTML performance tracker after every daily run

**Option A — Continuous daemon (recommended with systemd):**
```bash
# Alpaca paper trading (default — waits for market open, trades 15 min before close)
python main.py run

# Local persistent paper broker (no API key required; persists portfolio in logs/paper_broker.json)
python main.py --broker local run

# Live trading (requires BOTH ALPACA_PAPER=false in .env AND --live flag)
python main.py run --live
```

**Option B — Daily weekday cron job (`15:45 ET`, skips holidays automatically via `--only-if-open`):**
```cron
CRON_TZ=America/New_York
45 15 * * 1-5 /home/antigravity/rsi-trading-bot/scripts/run_daily.sh >> /home/antigravity/rsi-trading-bot/logs/cron.log 2>&1
```

Or install [`scripts/rsi-bot.service`](scripts/rsi-bot.service) with `systemd` to keep it running across reboots.

**Option C — Automated 5-Arm Experiment via GitHub Actions (`.github/workflows/daily-rsi-bot.yml`):**
Runs **5 parallel aggressiveness arms** every weekday at **15:45 US Eastern Time** (each with its own persistent \$100,000 portfolio under `logs/arms/<arm>/`):

| Arm | Oversold Buy | Overbought Sell | Profile |
| :--- | :---: | :---: | :--- |
| `conservative` | ≤ 25 | ≥ 75 | Deepest dips only, patient exits |
| `moderate` | ≤ 30 | ≥ 70 | Classic textbook daily RSI |
| `balanced` | ≤ 35 | ≥ 65 | Index-tuned pullbacks |
| `growth` | ≤ 40 | ≥ 65 | Active dip buyer on shallow pullbacks |
| `aggressive` | ≤ 45 | ≥ 60 | High-frequency swing entries & exits |

- Commits updated `logs/arms/` and a unified 5-arm comparison dashboard (`reports/live_dashboard.html`) back to `main` after each trading day.
- Run locally anytime with `python main.py --broker local run-arms` (or `python main.py arms-report` to refresh the dashboard).
- Add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` under **Settings → Secrets and variables → Actions** to use Alpaca's official market clock & historical bars (works out of the box via Yahoo Finance if unset).

## Running Tests
```bash
pytest -v
```
