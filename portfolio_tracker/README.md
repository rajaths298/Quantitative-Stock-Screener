# Portfolio watchlist

A small local web app: your holdings and watch-only names, live prices, gain/loss,
per-name **risk** (volatility bucket, ATR-suggested stop, dollars-at-risk), and a
rule-based **SELL / HOLD** flag (or **ALERT / WATCH** for names you don't own yet)
computed only from the target and stop-loss levels you set.

**Not financial advice.** Flags are threshold alerts; risk figures describe recent
movement; nothing here predicts prices.

## Open it

Double-click **`Portfolio Watchlist.command`** in the project folder (keep the
Terminal window it opens; closing it stops the app). Or from a terminal:

```bash
python run.py portfolio            # or: python -m portfolio_tracker
```

The browser opens automatically at `http://127.0.0.1:8765/`. Prices refresh on open
and via the **Refresh prices** button.

## Daily use

- **+ Add** — ticker, name, quantity, buy price, target, optional stop. Quantity 0
  (or blank) = **watch only**: the name sits on the list with ALERT/WATCH flags until
  you buy and edit in the real quantity.
- **Edit / Del** on each row; click any column header to sort; the search box filters
  by ticker or name.
- **Risk column** — 20-day annualised volatility bucketed LOW (<20%) / MED / HIGH
  (>35%).
- **Stop column** — your stop, or (marked *sugg.*) a 2.5×ATR suggestion below the
  current price when you haven't set one. Adopt it by editing the row.
- **At risk** — quantity × distance to the (effective) stop; the tile at the top sums
  it across the book. It assumes stops fill at their level — gaps fill worse.

## Where the data lives

`portfolio_tracker/data.json`, on this machine only (git-ignored). Quotes are cached
there too, so reopening offline shows the last known prices with their timestamp.
