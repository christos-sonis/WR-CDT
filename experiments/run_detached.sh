#!/usr/bin/env bash
# Starts (or resumes) experiments/run_all.sh as a user systemd service, so that it keeps running after the
# terminal is closed and after logout (on machines that kill all processes of a session at logout, nohup / tmux /
# screen are not enough).  After logout the user's systemd only keeps running if lingering is enabled:
#   loginctl enable-linger $USER
#
#   experiments/run_detached.sh                   # uses the python on the PATH; or PYTHON=/path/to/python
#   systemctl --user status wrcdt-experiments     # running?
#   tail -f cache/logs/run_all.log                # progress (each step has its own log in cache/logs/)
#   systemctl --user stop wrcdt-experiments       # stop; stored chunks are kept, start again to resume
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$(command -v "${PYTHON:-python}")
UNIT=${UNIT:-wrcdt-experiments}
mkdir -p "$ROOT/cache/logs"
systemd-run --user --unit="$UNIT" --collect --working-directory="$ROOT" \
    --setenv=PYTHON="$PY" --setenv=JOBS="${JOBS:-12}" ${JOBS_RECOVERY:+--setenv=JOBS_RECOVERY="$JOBS_RECOVERY"} \
    /bin/bash -c "exec experiments/run_all.sh >> cache/logs/run_all.log 2>&1"
echo "started user service $UNIT (python: $PY); log: $ROOT/cache/logs/run_all.log"
