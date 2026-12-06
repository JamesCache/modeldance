#!/usr/bin/env bash
# Headless screenshots of the local dashboard (default http://127.0.0.1:8765).
set -e
URL=${1:-http://127.0.0.1:8765/}
OUT=$(cd "$(dirname "$0")/.." && pwd)/screenshots-kept
mkdir -p "$OUT"
CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser)
"$CHROME" --headless=new --no-sandbox --disable-gpu --hide-scrollbars --virtual-time-budget=8000 \
  --window-size=1500,1150 --screenshot="$OUT/dashboard_top.png" "$URL" 2>/dev/null
"$CHROME" --headless=new --no-sandbox --disable-gpu --hide-scrollbars --virtual-time-budget=8000 \
  --window-size=1500,3350 --screenshot="$OUT/dashboard_full.png" "$URL" 2>/dev/null
ls -la "$OUT"
