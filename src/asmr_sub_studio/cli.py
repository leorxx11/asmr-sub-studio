"""CLI entry point: `uv run asmr-sub-studio`."""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser

import uvicorn

from asmr_sub_studio.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="ASMR Sub Studio — Local Web UI")
    parser.add_argument(
        "--host",
        default=os.environ.get("ASMR_STUDIO_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("ASMR_STUDIO_PORT", "7860")),
        help="Bind port (default: 7860)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the web browser automatically",
    )
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:

        def _open():
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(f"ASMR Sub Studio running at {url}")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
