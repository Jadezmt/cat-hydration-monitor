#!/bin/sh
# Copies events and heartbeat frames from the Pi into ./data_pi for development.
# Events still being written ("*.open") are skipped. Nothing on the Pi changes.
set -eu
PI="${POLO_PI:-jade@192.168.6.132}"
cd "$(dirname "$0")/.."
mkdir -p data_pi
rsync -a --exclude '*.open' --exclude 'polo.db*' "$PI:polo-data/" data_pi/
echo "events: $(find data_pi/events -name event.json 2>/dev/null | wc -l | tr -d ' ')"
