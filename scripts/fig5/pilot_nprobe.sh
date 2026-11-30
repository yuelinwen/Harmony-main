#!/bin/bash
# Faiss pilot: recall vs nprobe for each dataset and k (one process, one index
# build each, nothing saved to disk), then pick 30 nprobes per (dataset, k)
# into ~/Dataset/<ds>/result/nprobes_k<k>.txt for run_fig5.sh.
# usage: pilot_nprobe.sh DATASET [DATASET ...]
cd ~/Harmony-main || exit 1
HERE=$(dirname "$(readlink -f "$0")")
DATA=/home/ubuntu/Dataset
PROBES="1 2 3 4 5 6 8 10 12 16 20 24 32 40 48 64 80 96 128 160 192 256 320 384 512 640 768 1024"
for ds in "$@"; do
  nb=$(( $(stat -c %s $DATA/$ds/origin/${ds}_base.fvecs) / (4 * ($(od -An -t d4 -N4 $DATA/$ds/origin/${ds}_base.fvecs) + 1)) ))
  nlist=$(python3 -c "import math; print(int(math.sqrt($nb)))")
  list=$(for p in $PROBES; do [ $p -le $nlist ] && printf "%s " $p; done)
  for k in 20 100; do
    log=$DATA/$ds/result/pilot_k$k.log
    echo "=== $ds k=$k nb=$nb nlist=$nlist"
    mpirun -n 1 release/bin/query --benchmarks_path $DATA --dataset $ds --k $k \
        --no_save_index --run_faiss --nprobes $list > $log 2>&1
    echo "exit=$?"
    python3 "$HERE/pick_nprobes.py" $log $nlist $DATA/$ds/result/nprobes_k$k.txt
  done
done
