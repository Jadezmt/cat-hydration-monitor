#!/bin/sh
# Deploys the app to the Pi: tests, copy, switch, health check, and back again
# if the new release is not healthy.
#
#   scripts/deploy_pi.sh              deploy the code in this folder
#   scripts/deploy_pi.sh --no-tests   the same, without running the tests first
#   scripts/deploy_pi.sh --status     what is live on the Pi, and the kept backups
#   scripts/deploy_pi.sh --rollback   return to the release before (add --restore-db
#                                     when that release needs the older database)
#   scripts/deploy_pi.sh --capture    copy pi/capture.py and let cron restart it
#
# The new code is copied to ~/polo-water/polo.next beside the running code, so
# the slow part happens while the old release is still serving. pi/release.py
# then does the switch on the Pi; its header describes the steps. The exit
# status is that of release.py: 0 live, 1 rolled back, 2 a person has to look.
#
# The Pi keeps three processes alive from jade's crontab, each behind a lock
# file so that cron starts one only when it is not running:
#
#   */5 * * * * flock -n /tmp/polo-capture.lock python3 $HOME/polo-water/pi/capture.py >/dev/null 2>&1
#   */5 * * * * cd $HOME/polo-water && flock -n /tmp/polo-worker.lock .venv/bin/python -m polo.worker >/dev/null 2>&1
#   */5 * * * * cd $HOME/polo-water && flock -n /tmp/polo-web.lock .venv/bin/uvicorn polo.web.app:app --host 0.0.0.0 --port 8000 --no-access-log --log-level warning --timeout-graceful-shutdown 5 >/dev/null 2>&1
#
# A deploy leaves capture alone, because restarting it cuts off an event that
# is being recorded.
set -eu

PI="${POLO_PI:-jade@192.168.6.132}"
cd "$(dirname "$0")/.."

tool() {
    rsync -az pi/release.py "$PI:polo-water/release.py"
    ssh "$PI" python3 polo-water/release.py "$@"
}

run_tests=1
case "${1:-}" in
    --status)
        tool status
        exit ;;
    --rollback)
        shift
        tool rollback "$@"
        exit ;;
    --capture)
        rsync -az pi/capture.py "$PI:polo-water/pi/"
        # On standard input, not on the command line: pkill -f would otherwise
        # match the remote shell itself and cut the connection.
        echo 'pkill -f "polo-water/pi/capture\.py" || true' | ssh "$PI" sh -s
        echo "capture stopped; cron starts it again within 5 minutes"
        exit ;;
    --no-tests)
        run_tests=0 ;;
    "") ;;
    *)
        echo "unknown option: $1" >&2
        exit 64 ;;
esac

# The release is named after the commit; "-dirty" says it holds more than that.
release="$(git rev-parse --short HEAD 2>/dev/null || echo unversioned)"
if [ -n "$(git status --porcelain -- polo requirements.txt 2>/dev/null)" ]; then
    release="$release-dirty"
fi

if [ "$run_tests" -eq 1 ]; then
    echo "running the tests"
    .venv/bin/python -m pytest -q -x
fi

echo "copying release $release to $PI"
# Files that did not change are hard links to the live ones (--link-dest), so
# only what changed is sent and written to the SD card. polo/eval runs on the
# development machine only.
rsync -az --delete --exclude '__pycache__' --exclude 'eval/' --exclude 'RELEASE' \
    --link-dest=../polo polo/ "$PI:polo-water/polo.next/"
rsync -az requirements.txt "$PI:polo-water/requirements.next"

# New packages go in before the switch. They only ever add to the virtualenv,
# which the running release does not notice.
ssh "$PI" sh -s <<'EOF'
set -eu
cd ~/polo-water
if ! cmp -s requirements.next requirements.txt; then
    echo "requirements.txt changed: installing"
    ~/.local/bin/uv pip install -q --python .venv/bin/python -r requirements.next
    cp requirements.next requirements.txt
fi
rm -f requirements.next
EOF

tool activate --release "$release"
