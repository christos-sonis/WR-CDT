#!/usr/bin/env bash
# Runs every experiment of the paper, then the tables and figures, in this order:
#   tests, LinMNIST (with the merged classes), recovery of affine maps, Chinese characters with 5000 and with
#   50 000 queries, tables and figures.
# Every experiment prints a run-time estimate before it starts and stores its intermediate results in cache/, so a
# second call continues where the first one stopped.  Logs: cache/logs/<step>.log.
#
#   experiments/run_all.sh                       # with the python on the PATH (the conda environment "wrcdt")
#   PYTHON=/path/to/python experiments/run_all.sh
#   JOBS=12 JOBS_RECOVERY=30 experiments/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
JOBS=${JOBS:-12}                                           # Radon transforms are memory-bound: about 12 processes
JOBS_RECOVERY=${JOBS_RECOVERY:-$(( $(nproc) > 2 ? $(nproc) - 2 : 1 ))}
mkdir -p cache/logs

step() {
    local name=$1; shift
    echo "$(date '+%F %T') START $name"
    if "$PY" "$@" > >(tee -a "cache/logs/$name.log") 2>&1; then
        echo "$(date '+%F %T') DONE  $name"
    else
        echo "$(date '+%F %T') FAILED $name (log: cache/logs/$name.log)"; exit 1
    fi
}

step tests          -m pytest -q -p no:cacheprovider
step linmnist       experiments/linmnist.py --jobs "$JOBS"
step recovery       experiments/recovery.py --jobs "$JOBS_RECOVERY"
step chinese_5000   experiments/chinese.py --queries 5000 --jobs "$JOBS"
step chinese_50000  experiments/chinese.py --queries 50000 --jobs "$JOBS"
step figures_tables experiments/make_figures_tables.py
echo "$(date '+%F %T') ALL DONE"
