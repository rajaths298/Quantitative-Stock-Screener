#!/bin/zsh
# Double-click launcher for the Portfolio Watchlist app.
# Starts the local server and opens the page in your browser.
# Keep this Terminal window open while using the app; close it (or press Ctrl+C)
# to stop. Your data stays on this Mac in portfolio_tracker/data.json.
cd "$(dirname "$0")"
exec ./.venv/bin/python -m portfolio_tracker
