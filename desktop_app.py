"""
Launch the Microplastic Analyzer web UI in a native desktop window.

The FastAPI server is kept on loopback only and opens no browser window.
"""
from __future__ import annotations

import socket
import sys
import threading
import os
import logging
from pathlib import Path

import uvicorn
import webview


HOST = "127.0.0.1"
STARTUP_TIMEOUT_SECONDS = 90
logger = logging.getLogger("microplastic.desktop")


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def wait_for_server(url: str, server_thread: threading.Thread, timeout_seconds: float) -> None:
    import time
    import urllib.request

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not server_thread.is_alive():
            raise RuntimeError("The local API server stopped during startup. Check the desktop log.")
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"The local API server did not start within {timeout_seconds} seconds.")


def run_server(app, port: int) -> None:
    try:
        uvicorn.run(
            app,
            host=HOST,
            port=port,
            log_level="info",
            reload=False,
            workers=1,
        )
    except Exception:
        logger.exception("The local API server failed.")
        raise


class DesktopApi:
    """Functions the page can call that a browser does not offer."""

    def choose_folder(self) -> str | None:
        chosen = webview.windows[0].create_file_dialog(webview.FileDialog.FOLDER)
        return chosen[0] if chosen else None

    def exit(self) -> None:
        webview.windows[0].destroy()


def main() -> None:
    root = project_root()
    sys.path.insert(0, str(root))
    os.chdir(root)

    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MicroplasticAnalyzer" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_dir / "desktop.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        encoding="utf-8",
    )

    os.environ["MICROPLASTIC_LAZY_MODEL"] = "1"

    # Import the app directly so PyInstaller includes the API package and its routers.
    from api.main import app

    port = find_free_port()
    server_thread = threading.Thread(target=run_server, args=(app, port), daemon=True)
    server_thread.start()

    url = f"http://{HOST}:{port}"
    wait_for_server(url, server_thread, STARTUP_TIMEOUT_SECONDS)

    # Without this the window silently drops exported files instead of asking where to save.
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.create_window(
        "Microplastic Analyzer Pro",
        url=url,
        js_api=DesktopApi(),
        width=1360,
        height=800,
        resizable=True,
        text_select=True,
    )
    webview.start()


if __name__ == "__main__":
    main()
