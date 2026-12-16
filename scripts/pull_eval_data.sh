#!/bin/sh
# Brings the data the model comparison needs from the Pi to this Mac:
#   data_pi/pi_snapshot.db   a consistent snapshot of the Pi's database (events, labels)
#   data_pi/events/...       the frames of every event (via pull_events.sh)
# The snapshot is made in the Pi's RAM (/dev/shm); the Pi's data is only read
# (see polo/eval/pi_snapshot.py for the one harmless side effect).
# The database comes first: an event that is in the snapshot is then certain to
# have its frames in the copy that follows.
#
# Exit status: 0 = both pulled; 3 = frames pulled but the Pi has no database yet.
set -eu
PI="${POLO_PI:-jade@192.168.6.132}"
REMOTE_DB="${POLO_PI_DB:-polo-data/polo.db}"   # relative to the Pi user's home
cd "$(dirname "$0")/.."
mkdir -p data_pi
SNAPSHOT=data_pi/pi_snapshot.db
PYTHON=python3
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python

status=0
ssh "$PI" python3 - "$REMOTE_DB" < polo/eval/pi_snapshot.py > "$SNAPSHOT.part" || status=$?
if [ "$status" -eq 0 ]; then
    # Check what arrived before it replaces the previous snapshot.
    "$PYTHON" -c '
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
labels = dict(conn.execute("SELECT source, COUNT(*) FROM labels GROUP BY source"))
print(f"database snapshot: {events} events, {sum(labels.values())} labels {labels}")
' "$SNAPSHOT.part"
    mv "$SNAPSHOT.part" "$SNAPSHOT"
else
    rm -f "$SNAPSHOT.part"
    if [ "$status" -ne 3 ]; then
        echo "Could not snapshot the Pi's database (ssh or python exit status $status)." >&2
        exit "$status"
    fi
fi

sh scripts/pull_events.sh

if [ "$status" -eq 3 ]; then
    echo >&2
    echo "The Pi has no database yet ($PI:$REMOTE_DB does not exist)." >&2
    echo "Frames were pulled, but there are no events or labels to evaluate until the" >&2
    echo "Pi-side app has run and events have been labelled on the website." >&2
    [ -f "$SNAPSHOT" ] && echo "The older snapshot at $SNAPSHOT was left as it is." >&2
    exit 3
fi
echo "next: $PYTHON -m polo.eval split"
