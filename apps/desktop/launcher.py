"""Launch the bundled local API and open the embedded SLHead editor."""
from __future__ import annotations

import threading
import webbrowser

import uvicorn

from apps.api.main import app

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"


def _open_editor() -> None:
    webbrowser.open(URL, new=2)


if __name__ == "__main__":
    print("SLHead Studio is starting. Keep this window open while using the editor.")
    print(f"Editor: {URL}")
    threading.Timer(1.5, _open_editor).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
