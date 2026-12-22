#!/usr/bin/env bash
# scan of the oscill circuit (study slow-oscill-v7-tpe), for the server (40 cores).
# Run it inside screen, from an up-to-date checkout (git pull first):
#     screen -S scan ./run.sh      (detach: ctrl-a d, reattach: screen -r scan)
# Progress is logged in data/optuna/slow-oscill-v7-tpe.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/optuna
uv run circuits/oscill/optuna_scan.py run --hours 40 --sampler tpe --workers 36 \
    2>&1 | tee -a data/optuna/slow-oscill-v7-tpe.log
