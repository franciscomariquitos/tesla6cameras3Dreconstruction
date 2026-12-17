"""Start an ephemeral localhost server for the exported demo and test it in Chrome."""

import os
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

if __name__ == "__main__":
    web = Path(os.environ.get("CHECK_WEB", "results/oeiras/web")).resolve()
    if (
        not web.is_relative_to(Path("results").resolve())
        or not (web / "scene/timeline.json").is_file()
    ):
        raise ValueError("Select a generated web directory under results/")
    handler = partial(SimpleHTTPRequestHandler, directory=web)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                ["node", "scripts/check_viewer.mjs"],
                check=True,
                env={**os.environ, "PORT": str(server.server_port)},
            )
        finally:
            server.shutdown()
