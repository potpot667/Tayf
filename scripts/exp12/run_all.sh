#!/bin/bash
# Experiment 12 from the V2 datasets on, in order. Every step keeps what is finished, so it can be started again after an interruption.
cd "$(dirname "$0")/../.."; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=1
P="/c/Users/USER/radioconda/envs/tayf/python.exe -X utf8 -u"; L=data/ml/exp12
step() { echo "$(date +%H:%M) $*" >> $L/run_all.log; "${@:2}" > $L/$1.log 2>&1 || echo "   FAILED, see $1.log" >> $L/run_all.log; }
for v in V2a V2b V2c; do step build_$v $P -m tayf.ml.dataset_v2 $v; step check_$v $P scripts/exp12/3_check_dataset.py $v; step train_$v $P -m tayf.ml.compare_v2 train $v; done
step coverage $P scripts/exp12/5_real_coverage.py
step wide $P -m tayf.ml.compare_v2 wide V0 V1 V2a V2b V2c
step chirp $P -m tayf.ml.chirp_eval
step robust_errors $P -m tayf.ml.bandwidth_robust errors V2c
step robust_unseen $P -m tayf.ml.bandwidth_robust unseen V2a V2b V2c
step report $P -m tayf.ml.exp12_report
echo "$(date +%H:%M) finished" >> $L/run_all.log
