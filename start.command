#!/bin/bash
# Double-click in Finder, or run ./start.command [port]
cd "$(dirname "$0")" || exit 1
PORT="${1:-8173}"
(sleep 1; open "http://localhost:$PORT" 2>/dev/null) &
if command -v node >/dev/null; then exec node serve.mjs "$PORT"; fi
echo "Claudia is at http://localhost:$PORT  (Ctrl+C stops her)"
exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory app
