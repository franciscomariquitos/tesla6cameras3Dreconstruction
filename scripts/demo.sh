#!/usr/bin/env bash
# Serve only generated local assets, using the project's Python.
set -eu
cd "$(dirname "$0")/.."
web=results/oeiras/web
if [[ ! -s "$web/scene/timeline.json" || ! -s "$web/index.html" ]]; then
    echo "Missing export. Run the build stages in README.md first." >&2
    exit 1
fi
echo "Open http://127.0.0.1:${PORT:-8802}/ in Chrome. Press Ctrl+C to stop."
exec .venv/bin/python -m http.server "${PORT:-8802}" --bind 127.0.0.1 --directory "$web"
