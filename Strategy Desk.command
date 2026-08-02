#!/bin/zsh
# Double-click launcher for the Strategy Desk.
# Generates the backtested strategy's daily picks, tracks the ones you take, and
# rates them with the strategy's own exit rules. Keep this Terminal window open
# while using the app; close it (or press Ctrl+C) to stop.
cd "$(dirname "$0")"
exec ./.venv/bin/python -m strategy_desk
