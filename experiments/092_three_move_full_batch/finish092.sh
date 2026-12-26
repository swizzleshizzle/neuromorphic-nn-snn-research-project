#!/usr/bin/env bash
# EXP-092, on the VPS once the desktop chain is done: copy its records here, replay the walks
# (Gate V, one seed at a time, about 1 minute each), then aggregate (Gate H and the verdict).
# Prints the aggregate; exit 0 only when it produced a verdict.
set -u
REPO=${FINISH092_REPO:-/root/projects/neuromorphic-nn-snn-research-project}
E=experiments/092_three_move_full_batch
cd "$REPO" || exit 1
if [ -z "${FINISH092_NO_COPY:-}" ]; then
  scp -q -o BatchMode=yes -o ConnectTimeout=20 "desktop:D:/gpu083/repo/$E/outputs/exp092_*.json" "$E/outputs/" || { echo "copying the records failed"; exit 1; }
fi
export PYTHONPATH=src
.venv/bin/python -u $E/verify.py --gate-v || { echo "Gate V's replay did not finish"; exit 1; }
.venv/bin/python $E/aggregate.py | tee "$E/outputs/verdict092.txt"
exit "${PIPESTATUS[0]}"
