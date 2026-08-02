"""Launcher: ``python -m portfolio_tracker`` starts the server and opens the browser."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from . import server, store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="portfolio_tracker",
        description="Local portfolio watchlist with live prices and rule-based "
                    "SELL/HOLD flags (threshold alerts, not financial advice).",
    )
    parser.add_argument("--port", type=int, default=8765, help="Preferred port (default 8765).")
    parser.add_argument("--data", default=store.DEFAULT_PATH,
                        help="Path to the JSON data file (default: package directory).")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    args = parser.parse_args(argv)

    httpd = server.make_server(args.port, args.data)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Portfolio watchlist running at {url}")
    print(f"Data file: {args.data}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
