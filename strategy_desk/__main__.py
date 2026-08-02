"""Launcher: ``python -m strategy_desk`` starts the desk and opens the browser."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from . import server, store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="strategy_desk",
        description="Daily front-end of the backtested swing strategy: generates "
                    "picks, tracks the ones you take, and rates them with the "
                    "strategy's own exit rules. Not investment advice.",
    )
    parser.add_argument("--port", type=int, default=8767, help="Preferred port (default 8767).")
    parser.add_argument("--data", default=store.DEFAULT_PATH,
                        help="Path to the JSON data file (default: package directory).")
    parser.add_argument("--offline", action="store_true",
                        help="Synthetic data (demo/testing; no network).")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open the browser.")
    args = parser.parse_args(argv)

    httpd = server.make_server(args.port, args.data, offline=args.offline)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Strategy Desk running at {url}")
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
