#!/bin/bash
# Time-accuracy experiment (ADSampling Figure 5 style) on one Harmony cluster.
# For every dataset, k in {20,100}, interface and nprobe (15 per dataset and k,
# from pilot_nprobe.sh) it launches one Harmony run with --no_save_index.
#
# Interfaces (name = flag + layout):
#   baseline-hybrid     --baseline        2x2  (team 2, group 2, block 2)  Harmony
#   baseline-dimension  --baseline        1x4  (team 1, group 2, block 2)  Harmony-dimension
#   baseline-vector     --baseline        4x1  (team 4, group 4, block 2)  Harmony-vector
#   adsampling          --adsampling      2x2
#   adsampling-single   --adsampling-single 2x2
#   dade                --dade            2x2
#   dade-vector         --dade-vector     4x1  (DADE in its own dim order, team size 1)
#   dade-cross          --dade-cross      2x2  (PCA dims interleaved across the two slices)
#   faiss               single-node Faiss IVF (same nlist = sqrt(N)) on the master only,
#                       one process per dataset and k searching all 15 nprobes
#
# usage: [WORKERS="vdb7 vdb8 vdb9 vdb10"] [STAMP=YYYYMMDDHHMM] run_fig5.sh DATASET [DATASET ...]
#   WORKERS  the four worker hosts (default vdb2 vdb3 vdb4 vdb5); this host is the master
#   STAMP    reuse an earlier run's timestamp to resume it: runs whose log already
#            holds a result line are skipped
#   KS / IFACES / NPS  override the k list / interface list / nprobe list (smoke tests only)
#   EXTRA    extra flags for every Harmony run (not Faiss), e.g. EXTRA="--presume_nq 2000"
#            to resume GloVe points that ran out of memory; recorded in config.txt
#   Resuming appends to config.txt / env.txt, so every attempt stays on record.
# Output, one folder per interface: ~/expirementresult/<STAMP>-fig5-<interface>/
#   logs/<ds>_k<k>_np<nprobe>.log (faiss: logs/<ds>_k<k>_all.log), measurements/*.csv, env.txt, config.txt
# Progress: ~/expirementresult/<STAMP>-fig5.progress (one line per finished run)
# Run it detached so it survives logouts:  nohup run_fig5.sh sift deep > ~/fig5.out 2>&1 &
[ $# -gt 0 ] || { echo "usage: run_fig5.sh DATASET [DATASET ...]"; exit 1; }
cd ~/Harmony-main || exit 1
DATA=/home/ubuntu/Dataset
WORKERS=${WORKERS:-"vdb2 vdb3 vdb4 vdb5"}
KS=${KS:-"20 100"}
IFACES=${IFACES:-"faiss baseline-hybrid baseline-dimension baseline-vector adsampling adsampling-single"}
STAMP=${STAMP:-$(TZ=America/Toronto date +%Y%m%d%H%M)}
NPS=${NPS:-}
EXTRA=${EXTRA:-}
nps_of () { if [ -n "$NPS" ]; then echo $NPS; else cat $DATA/$1/result/nprobes_k$2.txt; fi; }
RES=~/expirementresult
PROG=$RES/${STAMP}-fig5.progress
BIN=release/bin/query
LIB=release/lib/libfaiss.so
HOSTS="localhost,$(echo $WORKERS | tr ' ' ',')"
M="mpirun -n 5 -bind-to none --host $HOSTS"

iface_args () {
  case $1 in
    baseline-hybrid)    echo "--baseline --team 2 --group 2 --block 2" ;;
    baseline-dimension) echo "--baseline --team 1 --group 2 --block 2" ;;
    baseline-vector)    echo "--baseline --team 4 --group 4 --block 2" ;;
    adsampling)         echo "--adsampling --team 2 --group 2 --block 2" ;;
    adsampling-single)  echo "--adsampling-single --team 2 --group 2 --block 2" ;;
    dade)               echo "--dade --team 2 --group 2 --block 2" ;;
    dade-vector)        echo "--dade-vector --team 4 --group 4 --block 2" ;;
    dade-cross)         echo "--dade-cross --team 2 --group 2 --block 2" ;;
    faiss)              echo "--run_faiss (single node)" ;;
    *) return 1 ;;
  esac
}

# --- checks before anything runs ---
for i in $IFACES; do iface_args $i > /dev/null || { echo "unknown interface $i"; exit 1; }; done
for ds in "$@"; do
  for k in $KS; do
    [ -f $DATA/$ds/result/groundtruth_$k.bin ] || { echo "missing $ds groundtruth_$k.bin"; exit 1; }
    [ -s $DATA/$ds/result/nprobes_k$k.txt ] || { echo "missing $ds nprobes_k$k.txt (run pilot_nprobe.sh)"; exit 1; }
  done
done
mkdir -p $RES
ENV=$RES/${STAMP}-fig5.env.txt
[ -f $ENV ] && { echo "== earlier attempt"; cat $ENV; } >> $RES/${STAMP}-fig5.env.history.txt
{
  echo "master $(hostname), workers: $WORKERS"
  echo "binary md5 per node (query, libfaiss):"
  echo "$(hostname) $(md5sum $BIN $LIB | cut -c1-32 | tr '\n' ' ')"
  for h in $WORKERS; do
    echo "$h $(ssh -o BatchMode=yes $h "cd ~/Harmony-main && md5sum $BIN $LIB" | cut -c1-32 | tr '\n' ' ')"
  done
  echo "groundtruth md5:"
  for ds in "$@"; do for k in $KS; do md5sum $DATA/$ds/result/groundtruth_$k.bin; done; done
  echo "nprobes:"
  for ds in "$@"; do for k in $KS; do echo "$ds k=$k: $(nps_of $ds $k)"; done; done
} > $ENV
nodes=$(( $(echo $WORKERS | wc -w) + 1 ))
if [ "$(grep -cE '^[a-z0-9-]+ [0-9a-f]{32} [0-9a-f]{32}' $ENV)" != $nodes ] || \
   [ "$(grep -E '^[a-z0-9-]+ [0-9a-f]{32} [0-9a-f]{32}' $ENV | cut -d' ' -f2- | sort -u | wc -l)" != 1 ]; then
  echo "BINARY MISMATCH or unreachable worker, see $ENV"; exit 1
fi

total=0
for ds in "$@"; do for k in $KS; do total=$(( total + $(nps_of $ds $k | wc -w) * $(echo $IFACES | wc -w) )); done; done
for i in $IFACES; do
  OUT=$RES/${STAMP}-fig5-$i
  mkdir -p $OUT/logs $OUT/measurements
  { echo "== attempt $(date '+%F %T')"; cat $ENV; } >> $OUT/env.txt
  echo "$(date '+%F %T') interface: $i ($(iface_args $i)) | datasets: $* | k: $KS | --no_save_index | workers: $WORKERS${EXTRA:+ | extra: $EXTRA}" >> $OUT/config.txt
done
cp "$0" $RES/${STAMP}-fig5.run_fig5.sh
echo "$(date '+%F %T') start: $total runs, datasets: $*, k: $KS, interfaces: $IFACES${EXTRA:+, extra: $EXTRA}" >> $PROG

n=0
for ds in "$@"; do
  for k in $KS; do
    for i in $IFACES; do
      OUT=$RES/${STAMP}-fig5-$i
      if [ $i = faiss ]; then
        # one single-node process searches every nprobe of this dataset and k
        nps=$(nps_of $ds $k)
        cnt=$(echo $nps | wc -w)
        n=$(( n + cnt ))
        log=$OUT/logs/${ds}_k${k}_all.log
        if [ -f $log ] && [ "$(grep -c '^Faiss nprobe' $log)" = "$cnt" ]; then
          continue  # finished in an earlier attempt
        fi
        timeout 7200 mpirun -n 1 $BIN --benchmarks_path $DATA --dataset $ds --k $k --no_save_index \
            --run_faiss --nprobes $nps > $log 2>&1
        rc=$?
        echo "$(date '+%F %T') [$n/$total] $ds k=$k faiss nprobes=$cnt exit=$rc lines=$(grep -c '^Faiss nprobe' $log)" >> $PROG
        continue
      fi
      for np in $(nps_of $ds $k); do
        n=$(( n + 1 ))
        log=$OUT/logs/${ds}_k${k}_np${np}.log
        if [ -f $log ] && grep -q "^recall" $log; then
          continue  # finished in an earlier attempt
        fi
        timeout 7200 $M $BIN --benchmarks_path $DATA --dataset $ds --k $k --nprobes $np --no_save_index \
            $(iface_args $i) $EXTRA --measurements_dir $OUT/measurements > $log 2>&1
        rc=$?
        res=$(grep -m1 "^recall" $log)
        echo "$(date '+%F %T') [$n/$total] $ds k=$k $i np=$np exit=$rc $res" >> $PROG
      done
    done
  done
done
echo "$(date '+%F %T') ALL DONE" >> $PROG
