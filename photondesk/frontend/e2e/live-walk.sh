#!/usr/bin/env bash
# Runs live-scripts.spec.ts against PhotonDesk and a stub PhotonLive, all three on free ports, with nothing of the user's:
#   PYTHON=/path/to/python e2e/live-walk.sh DIST      DIST = a build (npx vite build --outDir DIST), so the shipped one is not touched
set -euo pipefail
cd "$(dirname "$0")/.."
dist=$(realpath "$1"); shift
repo=$(realpath ../..); python=${PYTHON:-$repo/.venv/bin/python}; home=$(mktemp -d)
read -r stub back front < <("$python" -c 'import socket; s=[socket.socket() for _ in range(3)]; [x.bind(("127.0.0.1",0)) for x in s]; print(*(x.getsockname()[1] for x in s))')
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$home"' EXIT
export PYTHONPATH="$repo/photondesk/backend:$repo" XDG_CONFIG_HOME="$home/config" PHOTONDESK_CAPABILITY_TOKEN=walk PHOTONDESK_DEV_PROXY_CAPABILITY=walk \
  PHOTONDESK_ALLOWED_HOST="127.0.0.1:$back" PHOTONDESK_ORIGIN="http://127.0.0.1:$front" PHOTONTEST_LIVE_DAEMON_URL="http://127.0.0.1:$stub" \
  PHOTONDESK_DB_PATH="$home/desk.db" PHOTONDESK_DATA_DIR="$home/data" PHOTONDESK_SCRIPTS_DIR="$home/scripts" PHOTONDESK_BACKEND_PORT="$back" \
  PHOTONDESK_FRONTEND_PORT="$front" PHOTONDESK_FRONTEND_HOST=127.0.0.1 PHOTONDESK_PLAYWRIGHT_BACKEND_PORT="$back" PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT="$front" \
  PHOTONDESK_PLAYWRIGHT_REUSE_SERVERS=1
unset PHOTONTEST_LIVE_API_TOKEN PHOTONDESK_LIVE_DAEMONS PHOTONDESK_SERVE_STATIC
"$python" "$repo/photondesk/backend/tests/live_stub_daemon.py" --port "$stub" > "$home/stub.log" 2>&1 &
(cd "$repo/photondesk/backend" && exec "$python" -m uvicorn photondesk.main:app --host 127.0.0.1 --port "$back") > "$home/desk.log" 2>&1 &
node node_modules/vite/bin/vite.js preview --outDir "$dist" --host=127.0.0.1 --port="$front" --strictPort > "$home/vite.log" 2>&1 &
for _ in $(seq 150); do curl -sf -o /dev/null -H 'X-PhotonDesk-Capability: walk' "http://127.0.0.1:$back/api/health" && curl -sf -o /dev/null "http://127.0.0.1:$stub/health" \
  && curl -sf -o /dev/null "http://127.0.0.1:$front" && break; sleep 1; done
node node_modules/@playwright/test/cli.js test e2e/live-scripts.spec.ts "$@" || { tail -20 "$home"/*.log; exit 1; }
