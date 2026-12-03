import argparse
import tempfile
from pathlib import Path

import httpx2 as httpx
import uvicorn

from sleepwalker.server.core.storage import TemporaryStorage

from .app import create_ui_app


def main():
    parser = argparse.ArgumentParser(description="Run the Sleepwalker browser UI locally; signals are plotted here, everything else goes to the API.")
    parser.add_argument("--api", default="http://127.0.0.1:6006", help="URL of the Sleepwalker API server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6007)
    parser.add_argument("--storage", type=Path, default=Path(tempfile.gettempdir()) / "sleepwalker-ui", help="Directory for the local EDF copies of this UI.")
    args = parser.parse_args()
    # No read timeout: uploads, downloads and job event streams can take long.
    api = httpx.AsyncClient(base_url=args.api, timeout=httpx.Timeout(None, connect=10))
    uvicorn.run(create_ui_app(api, TemporaryStorage(args.storage.expanduser().absolute())), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
