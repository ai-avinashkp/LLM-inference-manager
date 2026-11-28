"""Launcher: `python -m app` opens a desktop window (pywebview), `--browser` uses the
default browser, `--headless` only runs the server."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser

import httpx
import uvicorn


def _already_running(url: str) -> bool:
    try:
        return httpx.get(url + "/api/meta", timeout=1).status_code == 200
    except httpx.HTTPError:
        return False


def main() -> None:
    from .config import DATA_DIR, load_settings

    if sys.stdout is None or sys.stderr is None:  # pythonw (no console): log to a file
        log = open(DATA_DIR / "app.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log

    s = load_settings()
    ap = argparse.ArgumentParser(prog="llamaserve")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="open in the default browser")
    mode.add_argument("--headless", action="store_true", help="run the server only")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=s.ui_port)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"

    if _already_running(url):
        print(f"llamaServe is already running at {url}")
        if not a.headless:  # headless never opens a window or browser
            _show(url, browser=a.browser)
        return

    config = uvicorn.Config("app.main:app", host=a.host, port=a.port, log_level="warning")
    server = uvicorn.Server(config)

    if a.headless:
        print(f"llamaServe UI: {url}")
        server.run()
        return

    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    print(f"llamaServe UI: {url}")

    if a.browser or not _show(url, browser=False):
        if not a.browser:
            print("Desktop window unavailable, using the browser instead.")
        webbrowser.open(url)
        try:
            while t.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass

    server.should_exit = True  # triggers lifespan shutdown (stops the router if configured)
    t.join(timeout=15)


def _show(url: str, browser: bool) -> bool:
    """Open a pywebview window and block until it is closed. False if pywebview fails."""
    if browser:
        webbrowser.open(url)
        return True
    try:
        import webview

        webview.create_window("llamaServe", url, width=1320, height=880, min_size=(900, 600),
                              text_select=True)
        webview.start(private_mode=False)
        return True
    except Exception as e:  # WebView2 runtime missing, etc.
        print(f"pywebview error: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    main()
