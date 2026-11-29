#!/bin/bash
# Paper ch6 run suite for Harmony-main (author's code + measurement harness).
# Adapted from the Harmony-o run_suite.sh (commit 63f30fe): same runs, but no
# --backend flag, data under ~/Dataset, code under ~/Harmony-main.
#
# usage: run_suite.sh [--VARIANT] [DATASET ...]
#   --VARIANT  the interface every Harmony run is launched with; default --baseline
#   DATASET    default: every ~/Dataset/<ds> that has origin/<ds>_base.fvecs
# Each suite gets its own folder ~/expirementresult/<YYYYMMDDHHMM Montreal>-<VARIANT>/,
# e.g. 202611282357-baseline (a second suite in the same minute gets -2, -3, ...).
# NOSAVE=1 passes --no_save_index: no index is written to disk, so every run rebuilds it
# (needed when base + index do not fit on disk, e.g. Tiny5M; slower, results unchanged).
# ADSampling settings go in ADS_ARGS, e.g. ADS_ARGS="--ads_eps0 1.0" run_suite.sh --adsampling sift
# Quick check without the full grid: NPS="16" LAYOUTS="2x2" ABL=0 SKEW=0 FAISS=0 run_suite.sh --baseline sift
VARIANT=baseline
if [ "${1#--}" != "$1" ]; then VARIANT=${1#--}; shift; fi
DATA=/home/ubuntu/Dataset
cd ~/Harmony-main || exit 1
if [ $# -gt 0 ]; then DATASETS="$*"; else
  DATASETS=$(for d in "$DATA"/*/; do d=$(basename "$d"); [ -f "$DATA/$d/origin/${d}_base.fvecs" ] && echo "$d"; done)
fi
for ds in $DATASETS; do
  [ -f "$DATA/$ds/origin/${ds}_base.fvecs" ] || { echo "no dataset $DATA/$ds"; exit 1; }
done
NPS=${NPS:-"16 32 64 128"}
LAYOUTS=${LAYOUTS:-"1x4 2x2 4x1"}
ABL=${ABL:-1}; SKEW=${SKEW:-1}; FAISS=${FAISS:-1}
NOSAVE=${NOSAVE:-0}
SAVEFLAG=""; [ "$NOSAVE" = 1 ] && SAVEFLAG="--no_save_index"

BIN=release/bin/query
LIB=release/lib/libfaiss.so
if ! $BIN --help 2>&1 | grep -qE -- "--$VARIANT( |\]|$)"; then
  echo "the binary has no --$VARIANT flag"; exit 1
fi

STAMP=$(TZ=America/Toronto date +%Y%m%d%H%M)
OUT=~/expirementresult/${STAMP}-${VARIANT}
i=2; while [ -e "$OUT" ]; do OUT=~/expirementresult/${STAMP}-${VARIANT}-$i; i=$((i + 1)); done
LOG=$OUT/logs
mkdir -p "$LOG"
cp "$0" "$OUT/run_suite.sh"
echo "$OUT"
echo "variant: --$VARIANT $ADS_ARGS | datasets: $DATASETS | nprobes: $NPS | layouts: $LAYOUTS | abl=$ABL skew=$SKEW faiss=$FAISS nosave=$NOSAVE" | tee "$OUT/config.txt"

HOSTS=localhost,vdb2,vdb3,vdb4,vdb5
M="mpirun -n 5 -bind-to none --host $HOSTS"

# all five nodes must run the same binary and the same libfaiss
{
  echo "binary md5 per node (query, libfaiss):"
  echo "vdb1 $(md5sum $BIN $LIB | cut -c1-32 | tr '\n' ' ')"
  for h in vdb2 vdb3 vdb4 vdb5; do
    echo "$h $(ssh -o BatchMode=yes $h "cd ~/Harmony-main && md5sum $BIN $LIB" | cut -c1-32 | tr '\n' ' ')"
  done
  echo "groundtruth md5 (start of suite; missing = computed by the first faiss run):"
  for ds in $DATASETS; do md5sum "$DATA/$ds/result/groundtruth_100.bin" 2>&1; done
} > "$OUT/env.txt"
if [ "$(grep -cE '^vdb' "$OUT/env.txt")" != 5 ] || [ "$(grep -E '^vdb' "$OUT/env.txt" | cut -d' ' -f2- | sort -u | wc -l)" != 1 ]; then
  echo "BINARY MISMATCH, see $OUT/env.txt"; exit 1
fi

run () {  # every Harmony run of this suite appends to $OUT/measurements/*.csv
  tag=$1; shift
  echo "### $tag  $*"
  timeout 7200 $M $BIN --benchmarks_path $DATA --k 100 --cache $SAVEFLAG --$VARIANT $ADS_ARGS \
      --measurements_dir "$OUT/measurements" "$@" > "$LOG/$tag.log" 2>&1
  echo "exit=$?"
  grep -E "^HSTATS|^HPRUNE" "$LOG/$tag.log"
}
layout () {  # NxM -> team/group/block, as in the Harmony-o suite
  case $1 in
    1x4) echo "--team 1 --group 2 --block 2" ;;   # Harmony-dimension
    2x2) echo "--team 2 --group 2 --block 2" ;;   # Harmony
    4x1) echo "--team 4 --group 4 --block 2" ;;   # Harmony-vector
  esac
}

for ds in $DATASETS; do
  echo "======================================== $ds $(date +%H:%M:%S)"
  rm -rf "$DATA/$ds/index"
  if [ "$FAISS" = 1 ]; then
    for np in $NPS; do
      tag=${ds}_faiss_np$np
      echo "### $tag"
      timeout 7200 mpirun -n 1 $BIN --benchmarks_path $DATA \
          --dataset $ds --k 100 --cache $SAVEFLAG --nprobes $np --run_faiss > "$LOG/$tag.log" 2>&1
      echo "exit=$?"; grep -E "Faiss nprobe" "$LOG/$tag.log" | tail -1
    done
    rm -rf "$DATA/$ds/index"   # a large dataset cannot hold the faiss and harmony index at once
  fi
  for lay in $LAYOUTS; do
    for np in $NPS; do run ${ds}_${lay}_np$np --dataset $ds $(layout $lay) --nprobes $np; done
  done
  if [ "$ABL" = 1 ]; then
    run ${ds}_abl_blocksend --dataset $ds $(layout 1x4) --nprobes 32 --blockSend
    run ${ds}_abl_noprune   --dataset $ds $(layout 1x4) --nprobes 32 --disablePruning
    run ${ds}_abl_noorder   --dataset $ds $(layout 1x4) --nprobes 32 --disableOrderOpt
  fi
  if [ "$SKEW" = 1 ]; then
    for r in 0.0 0.4 0.8; do
      run ${ds}_skew_w$r --dataset $ds $(layout 2x2) --nprobes 32 \
          --HardInBalance --HardInBalanceTeam 2 --HardInBalanceRatio $r
    done
  fi
  rm -rf "$DATA/$ds/index"
  df -h ~ | tail -1
done

python3 "$(dirname "$(readlink -f "$0")")/extract_suite.py" "$OUT" > "$OUT/summary.json" \
  && echo "summary: $OUT/summary.json" || echo "extract_suite.py failed, see above"
echo "ALL DONE $(date +%H:%M:%S)  ->  $OUT"
