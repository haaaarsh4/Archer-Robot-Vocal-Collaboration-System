#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP="$(dirname "$HERE")"
ROOT="$(dirname "$DESKTOP")"

OUT="${ARCHER_SCREENSHOT:-/tmp/archer-robot-smoke.png}"
DELAY="${ARCHER_SCREENSHOT_DELAY:-8000}"
LOG="${TMPDIR:-/tmp}/archer-robot-desktop.log"

rm -f "$OUT"
: >"$LOG" 2>/dev/null || true

ELECTRON="$DESKTOP/node_modules/.bin/electron"
if [ ! -x "$ELECTRON" ]; then
  echo "Electron is not installed. Run: (cd desktop && npm install)" >&2
  exit 2
fi

echo "starting the app (log: $LOG)"
(
  cd "$DESKTOP"
  ARCHER_SCREENSHOT="$OUT" ARCHER_SCREENSHOT_DELAY="$DELAY" \
    "$ELECTRON" . --no-sandbox >/dev/null 2>&1
) &
APP_PID=$!

for _ in $(seq 1 120); do
  if [ -f "$OUT" ]; then
    break
  fi
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    break
  fi
  sleep 5
done

wait "$APP_PID" 2>/dev/null || true

if [ ! -f "$OUT" ]; then
  echo "FAILED: the window never rendered. Last app log lines:" >&2
  tail -20 "$LOG" >&2 || true
  exit 1
fi

echo "window rendered: $OUT ($(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") bytes)"
grep -E "^\[(boot|backend|sidecar)\]" "$LOG" | tail -6 || true
