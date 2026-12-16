#!/usr/bin/env bash
# Daily cron wrapper for the RSI Trading Bot.
# Example crontab (runs Mon-Fri at 15:45 America/New_York):
#   CRON_TZ=America/New_York
#   45 15 * * 1-5 /home/antigravity/rsi-trading-bot/scripts/run_daily.sh >> /home/antigravity/rsi-trading-bot/logs/cron.log 2>&1

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs reports

# Default uses Alpaca paper trading (reads .env). Pass --broker local to run without API keys.
.venv/bin/python main.py once --only-if-open "$@"
