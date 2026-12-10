#!/usr/bin/env bash
# Unattended, resumable two-way signing pull (about 1.5 hours for 2010-2025 with 6 workers).
#
# Usage (from the project root, with the virtual environment set up):
#     scripts/pull_signing_resumable.sh                       # full START_DATE..END_DATE
#     scripts/pull_signing_resumable.sh --start 2015-01-01 --end 2015-12-31
#
# Any extra arguments go to src/signing_divergence.py pull. Days already on disk
# are skipped, so this can be stopped (Ctrl-C) and restarted at any time. If a
# run ends with failed days (e.g. a long network outage), it waits and tries
# again. On macOS the machine is kept awake with caffeinate; keep it plugged in
# with the lid open. Progress: tail -f _data/pull_signing.log
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-.venv/bin/python}"
WORKERS="${WORKERS:-6}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-6}"
KEEP_AWAKE=()
if command -v caffeinate >/dev/null 2>&1; then KEEP_AWAKE=(caffeinate -ims); fi

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  echo "$(date '+%F %T') signing pull attempt $attempt/$MAX_ATTEMPTS"
  if ${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} "$PY" src/signing_divergence.py pull --workers "$WORKERS" "$@"; then
    echo "$(date '+%F %T') signing pull complete"
    exit 0
  fi
  echo "$(date '+%F %T') some days failed; retrying in 5 minutes"
  sleep 300
done
echo "$(date '+%F %T') giving up after $MAX_ATTEMPTS attempts; rerun to resume" >&2
exit 1
