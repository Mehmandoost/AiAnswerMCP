#!/usr/bin/env bash
# Smoke-test MCP HTTP startup (same layout as docker-compose bind mount).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
"$PY" -m pytest tests/test_mcp_http_app.py -q
"$PY" -c 'from mcp_servers.http_app import create_starlette_app; create_starlette_app(); print("create_starlette_app: ok")'
timeout 3 "$PY" -m mcp_servers.run_http >/tmp/mcp_http_smoke.log 2>&1 &
pid=$!
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
  echo 'run_http exited early:'
  cat /tmp/mcp_http_smoke.log
  exit 1
fi
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
grep -q 'Uvicorn running' /tmp/mcp_http_smoke.log
echo 'run_http: ok'
