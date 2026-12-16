#!/bin/sh
# Copies the app to the Pi and restarts the worker and the website.
#
# The Pi keeps three processes alive from jade's crontab, each behind a lock
# file so that cron starts one only when it is not running:
#
#   */5 * * * * flock -n /tmp/polo-capture.lock python3 $HOME/polo-water/pi/capture.py >/dev/null 2>&1
#   */5 * * * * cd $HOME/polo-water && flock -n /tmp/polo-worker.lock .venv/bin/python -m polo.worker >/dev/null 2>&1
#   */5 * * * * cd $HOME/polo-water && flock -n /tmp/polo-web.lock .venv/bin/uvicorn polo.web.app:app --host 0.0.0.0 --port 8000 --no-access-log --log-level warning --timeout-graceful-shutdown 5 >/dev/null 2>&1
#
# This script starts the worker and the website again at once instead of
# waiting for cron. It leaves capture alone unless called with --capture,
# because restarting capture cuts off an event that is being recorded.
set -eu

PI="${POLO_PI:-jade@192.168.6.132}"
cd "$(dirname "$0")/.."

# polo/eval runs on the Mac only.
rsync -az --delete --exclude '__pycache__' --exclude 'eval/' polo/ "$PI:polo-water/polo/"
rsync -az requirements.txt "$PI:polo-water/"

if [ "${1:-}" = "--capture" ]; then
    rsync -az pi/capture.py "$PI:polo-water/pi/"
    echo 'pkill -f "polo-water/pi/capture\.py" || true' | ssh "$PI" sh -s
    echo "capture stopped; cron starts it again within 5 minutes"
fi

# The commands go to the remote shell on standard input, not on its command
# line: pkill -f would otherwise match that shell itself and cut the connection.
ssh "$PI" sh -s <<'EOF'
cd ~/polo-water
pkill -f "polo\.worker" || true
pkill -f "uvicorn polo\.web\.app" || true
sleep 2
setsid nohup flock -n /tmp/polo-worker.lock .venv/bin/python -m polo.worker >/dev/null 2>&1 </dev/null &
setsid nohup flock -n /tmp/polo-web.lock .venv/bin/uvicorn polo.web.app:app \
    --host 0.0.0.0 --port 8000 --no-access-log --log-level warning --timeout-graceful-shutdown 5 >/dev/null 2>&1 </dev/null &
sleep 4
pgrep -af "polo\.worker|uvicorn polo\.web\.app"
EOF
